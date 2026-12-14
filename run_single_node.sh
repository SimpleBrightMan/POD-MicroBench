#!/usr/bin/env bash
# Run inside the configured Ascend/Python environment, from the repository root.
set -euo pipefail
python=${PYTHON:-python}
mkdir -p results
suite=$(mktemp -d "$PWD/results/local-peer-XXXXXXXX")
echo "Suite: $suite"
for ep in 4 8; do
    for fabric in mesh clos6 hybrid; do
        dst="$suite/ep$ep-$fabric"
        mkdir "$dst"
        (
            if [[ $ep == 4 && -n ${POD_EP4_DEVICES:-} ]]; then export ASCEND_RT_VISIBLE_DEVICES="$POD_EP4_DEVICES"; fi
            npu-smi info > "$dst/devices.txt"
            runner=("$python" -m torch.distributed.run --standalone --nproc-per-node="$ep" bench.py
                    --ep "$ep" --output "$dst" --mode mte "urma-$fabric" "urma-$fabric-x2")
            "${runner[@]}" --verify-only --total 8 65536 --bytes 3584 12288 --batch 8 64 > "$dst/verify.log" 2>&1 || exit $?
            "${runner[@]}" > "$dst/perf.log" 2>&1
        ) || { echo "EP$ep $fabric failed; see $dst/{verify,perf}.log" >&2; exit 1; }
        echo "Finished EP$ep $fabric"
    done
done
"$python" report_xlsx.py "$suite"/ep*-*/ep*-* -o "$suite/EP4-EP8.xlsx"
