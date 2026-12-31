#!/usr/bin/env bash
# Compare the three decode boundaries on four idle SM80 GPUs without loading weights.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$root"
base=$(sed -n 's/^BASE=//p' scripts/config.sh)
[[ $base =~ ^[0-9a-f]{40}$ ]]
sha256sum --quiet --strict -c patches/SHA256SUMS
diff -u <(awk '{print $2}' patches/SHA256SUMS) <(printf '%s\n' patches/upstream/*.patch patches/recipe-only/*.patch)

work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
if [[ -n ${TENSORFOLD_SOURCE:-} ]]; then
  git clone -q --no-checkout -- "$TENSORFOLD_SOURCE" "$work/src"
else
  git clone -q --filter=blob:none --no-checkout https://github.com/ashhart/TensorFold.git "$work/src"
fi
git -C "$work/src" checkout -q --detach "$base"
[[ $(git -C "$work/src" rev-parse HEAD) == "$base" ]]
for tier in upstream recipe-only; do
  git -C "$work/src" -c user.name=benchmark -c user.email=benchmark@example.invalid \
    am -q "$root/patches/$tier/"*.patch
done
git -C "$work/src" diff --check "$base" HEAD
echo "Patched source tree $(git -C "$work/src" rev-parse 'HEAD^{tree}')"

cd "$work/src"
nvcc=$(readlink -f "$(command -v nvcc)")
"$nvcc" -std=c++17 -O3 --fmad=false -Izig/kernels/cuda -arch=sm_80 \
  -L"$(dirname "$nvcc")/../lib" zig/src/fabric/tp/gpu_decode_mhc.cu -o "$work/bench"
cd "$work"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
truncate -s 4096 ipc
pids=()
for rank in 0 1 2 3; do
  timeout 240 ./bench a2 "$rank" ipc >"rank-$rank.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
if ((failed)); then
  tail -n 12 rank-*.log >&2
  exit 1
fi

python3 - <<'PY'
import pathlib
import re
import statistics

logs = [pathlib.Path(f"rank-{rank}.log").read_text() for rank in range(4)]
for rank, log in enumerate(logs):
    passed = [int(n) for n in re.findall(r"^PASS rows=(\d+)", log, re.M)]
    if (passed != list(range(1, 17)) or "bad=0" not in log
            or "PASS planted packet corruption detected" not in log):
        raise SystemExit(f"Rank {rank} did not pass the output checks")


def timing(rows, arm):
    samples = []
    for pair in range(4):
        pattern = rf"^AB rows={rows} pair={pair} arm={arm} us=([0-9.]+)$"
        times = [re.findall(pattern, log, re.M) for log in logs]
        if any(len(t) != 1 or float(t[0]) <= 0 for t in times):
            raise SystemExit(f"Invalid timing for rows={rows} pair={pair} arm={arm}")
        samples.append(max(float(t[0]) for t in times))
    return statistics.median(samples)


print("Output checks passed on four ranks for 1–16 rows.")
print("Microseconds per operation, median of four trials using the slowest rank")
print("rows     fused    packed        A2   A2 vs fused")
for rows in (1, 2, 4, 8, 16):
    fused, packed, a2 = (timing(rows, arm) for arm in (3, 2, 5))
    print(f"{rows:4} {fused:9.2f} {packed:9.2f} {a2:9.2f} {a2/fused-1:12.1%}")
PY
