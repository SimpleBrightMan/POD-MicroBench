#!/usr/bin/env bash
# Run from the shared checkout on node 0. Each node owns eight consecutive ranks.
set -eo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_multinode.sh {2|4|8} --python PATH --cann PATH [options] [-- BENCH_ARGS...]

  --python PATH       Python executable or environment directory on every node
  --cann PATH         CANN root or set_env.sh on every node
  --container NAME    Run build and workers in this running Docker container on each host
  --hosts LIST        Ordered comma-separated SSH hosts, starting with this machine
                      (default: first N hosts of the reference EP64 launcher)
  --master-addr IPv4  Node 0 address reachable from all workers (default: first host)
  --master-port PORT  torchrun rendezvous port (default: 29600)
  --shmem-port PORT   SHMEM bootstrap port (default: 29630; also reserve PORT+2)
  --skip-build        Use the extension already built in the shared checkout

The default runtime is the host. The shared directory must have the same absolute
path on each worker, including inside containers. Arguments after -- go to bench.py.
EOF
}

die() { echo "run_multinode: $*" >&2; exit 2; }

worker() {
    local phase=$1 repo=$2 run=$3 rank=$4 nodes=$5 python=$6 cann=$7 addr=$8 port=$9 shmem_port=${10}
    shift 10
    cd -- "$repo"
    [[ -f "$run/READY" && -f bench.py ]] || die "shared run directory is unavailable on node $rank: $run"
    if [[ -d $python ]]; then python=${python%/}/bin/python; fi
    [[ -x $python && -f $python ]] || die "missing Python executable: $python"
    if [[ -d $cann ]]; then
        local candidate
        for candidate in "$cann/set_env.sh" "$cann/cann/set_env.sh" "$cann/ascend-toolkit/set_env.sh"; do
            if [[ -f $candidate ]]; then cann=$candidate; break; fi
        done
    fi
    [[ -f $cann ]] || die "missing CANN set_env.sh: $cann"
    source "$cann"
    local bin
    bin=$(dirname -- "$python")
    export PATH="$bin:$PATH" LD_LIBRARY_PATH="$bin/../lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    if [[ -n ${SHMEM_ROOT:-} ]]; then export LD_LIBRARY_PATH="$SHMEM_ROOT/lib:$LD_LIBRARY_PATH"; fi

    if [[ $phase == build ]]; then exec "$python" build.py; fi
    export DEEPEP_SHMEM_ENDPOINT="tcp://$addr:$shmem_port"
    export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-34000-34127}
    export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-34200-34327}
    export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
    [[ ! -e "$run/STOP" ]] || exit 1
    local pid=
    trap 'if [[ -n $pid ]]; then kill -TERM "$pid" 2>/dev/null || true; fi' EXIT
    trap 'exit 130' INT
    trap 'exit 143' HUP TERM
    "$python" -u -m torch.distributed.run --nnodes="$nodes" --nproc-per-node=8 --node-rank="$rank" \
        --master-addr="$addr" --master-port="$port" bench.py --ep "$((8*nodes))" --output "$run" "$@" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        if [[ -e "$run/STOP" ]]; then kill -TERM "$pid" 2>/dev/null || true; break; fi
        sleep 1
    done
    local rc=0
    wait "$pid" || rc=$?
    pid=
    return "$rc"
}

if [[ ${1:-} == --worker ]]; then shift; worker "$@"; exit; fi
case ${1:-} in
    -h|--help) usage; exit ;;
    2|4|8) nodes=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac
hosts=(141.61.54.180 141.61.54.176 141.61.54.172 141.61.54.168
       141.61.54.220 141.61.54.216 141.61.54.212 141.61.54.208)
hosts=("${hosts[@]:0:nodes}")
python= cann= container= addr= port=29600 shmem_port=29630 skip=0
while (($#)); do
    case $1 in
        --) shift; break ;;
        --skip-build) skip=1; shift; continue ;;
        -h|--help) usage; exit ;;
    esac
    [[ $# -ge 2 && -n $2 && $2 != --* ]] || die "missing value for $1"
    case $1 in
        --python) python=$2 ;;
        --cann) cann=$2 ;;
        --container) container=$2 ;;
        --hosts) IFS=, read -ra hosts <<< "$2" ;;
        --master-addr) addr=$2 ;;
        --master-port) port=$2 ;;
        --shmem-port) shmem_port=$2 ;;
        *) die "unknown option: $1 (put bench.py arguments after --)" ;;
    esac
    shift 2
done
[[ $python == /* && $cann == /* ]] || die "provide absolute paths for --python and --cann"
[[ -z $container || $container =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "invalid Docker container name"
[[ ${#hosts[@]} -eq nodes ]] || die "expected $nodes hosts in rank order"
declare -A seen
for host in "${hosts[@]}"; do
    [[ $host =~ ^([a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || die "invalid SSH host: $host"
    name=${host##*@}
    [[ -z ${seen[$name]:-} ]] || die "duplicate host: $name"
    seen[$name]=1
done
addr=${addr:-${hosts[0]##*@}}
[[ $addr =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}$ ]] || die "supply --master-addr with node 0's reachable IPv4 address"
IFS=. read -ra octets <<< "$addr"
for octet in "${octets[@]}"; do ((10#$octet <= 255)) || die "invalid IPv4 address: $addr"; done
for p in "$port" "$shmem_port"; do
    [[ $p =~ ^[1-9][0-9]{0,4}$ ]] && (( p >= 1024 && p <= 65535 )) || die "invalid port: $p"
done
(( shmem_port <= 65533 && port != shmem_port && port != shmem_port + 2 )) || die "SHMEM needs distinct ports N and N+2"

repo=$(pwd -P)
self="$repo/run_multinode.sh"
[[ -f $self && -f $repo/bench.py && -f $repo/build.py ]] || die "start in the POD-MicroBench shared checkout on node 0"
mkdir -p "$repo/results"
run=$(mktemp -d "$repo/results/launch-ep$((nodes*8))-XXXXXXXX")
touch "$run/READY"
printf 'EP%d   master %s:%s   runtime %s   logs %s\n' "$((nodes*8))" "$addr" "$port" "${container:-host}" "$run"

on_node() {
    local rank=$1 phase=$2 key remote
    shift 2
    local -a cmd=(env)
    for key in SHMEM_ROOT HCCL_NPU_SOCKET_PORT_RANGE HCCL_HOST_SOCKET_PORT_RANGE HCCL_OP_EXPANSION_MODE \
               HCCL_CONNECT_TIMEOUT GLOO_SOCKET_IFNAME HCCL_SOCKET_IFNAME ASCEND_RT_VISIBLE_DEVICES OMP_NUM_THREADS; do
        if [[ -v $key ]]; then cmd+=("$key=${!key}"); fi
    done
    cmd+=(bash "$self" --worker "$phase" "$repo" "$run" "$rank" "$nodes" "$python" "$cann" "$addr" "$port" "$shmem_port" "$@")
    if [[ -n $container ]]; then cmd=(docker exec "$container" "${cmd[@]}"); fi
    if ((rank == 0)); then
        "${cmd[@]}"
    else
        printf -v remote '%q ' "${cmd[@]}"
        ssh -n -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
            "${hosts[rank]}" "$remote"
    fi
}

# A rebuild writes the shared extension. Exclude overlapping runs during rebuild.
exec 9>"$repo/results/.extension.lock"
if ((skip)); then flock -s 9; else flock -x 9; on_node 0 build 2>&1 | tee "$run/build.log"; fi

pids=()
cleanup() {
    local rc=$?
    if ((rc)); then
        touch "$run/STOP"
        wait || true
        echo "Launch failed (exit $rc). Node logs: $run" >&2
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' HUP TERM
for ((rank=0; rank<nodes; ++rank)); do
    echo "node $rank   ${hosts[rank]}   $run/node$rank.log"
    on_node "$rank" run "$@" >"$run/node$rank.log" 2>&1 &
    pids[rank]=$!
done
while ((${#pids[@]})); do
    for rank in "${!pids[@]}"; do
        if ! kill -0 "${pids[rank]}" 2>/dev/null; then
            if wait "${pids[rank]}"; then unset 'pids[rank]'; else rc=$?; echo "node $rank failed: $run/node$rank.log" >&2; exit "$rc"; fi
        fi
    done
    if ((${#pids[@]})); then sleep 1; fi
done
printf 'Finished EP%d. Node logs: %s\n' "$((nodes*8))" "$run"
awk '/\/(bandwidth|verification)\.xlsx$/ {path=$0} END {if (path) print "Workbook: " path}' "$run/node0.log"
