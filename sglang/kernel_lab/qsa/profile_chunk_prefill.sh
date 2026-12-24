#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
report=${1:-"$script_dir/qsa_chunk_prefill.ncu-rep"}
if (($#)); then
    shift
fi

# In test_chunk_prefill.py, one correctness launch and five warmups precede timing.
exec ncu \
    --kernel-name-base function \
    --kernel-name 'regex:^_sparse_gqa_chunk_prefill$' \
    --launch-skip 6 \
    --launch-count 1 \
    --cache-control none \
    --clock-control none \
    --set detailed \
    --section MemoryWorkloadAnalysis_Tables \
    --export "$report" \
    "${PYTHON:-python3}" -B -u "$script_dir/test_chunk_prefill.py" "$@"
