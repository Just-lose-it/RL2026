#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python=.venv/bin/python
output=runs/main-matrix
mkdir -p "$output/logs"
exec 9>"$output/.lock"
flock -n 9 || { echo "Matrix batch already running" >&2; exit 1; }
"$python" -m pip freeze > "$output/environment.txt"
run_pair() {
    local family=$1 seed=$2
    echo "Starting $family/$seed at $(date -Is)"
    "$python" -u main_matrix.py train --family "$family" --seed "$seed" || return
    if [[ $seed == 11 && ( $family == NONE || $family == OBS ) ]]; then
        "$python" -u main_matrix.py evaluate --family "$family" --seed "$seed" --tests NONE OBS || return
    fi
    "$python" -u main_matrix.py evaluate --family "$family" --seed "$seed"
}
declare -A pids
failed=0
for seed in 11 22 33; do
    for family in NONE OBS ACT DYN; do
        run_pair "$family" "$seed" >> "$output/logs/$family-$seed.log" 2>&1 &
        pids[$family-$seed]=$!
    done
done
for key in NONE-11 OBS-11; do
    if ! wait "${pids[$key]}"; then
        echo "Failed $key; see $output/logs/$key.log" >&2
        failed=1
    fi
    unset 'pids[$key]'
done
if (( failed == 0 )); then
    "$python" -u main_matrix.py collect --pilot || failed=1
fi
for key in "${!pids[@]}"; do
    if ! wait "${pids[$key]}"; then
        echo "Failed $key; see $output/logs/$key.log" >&2
        failed=1
    fi
done
if (( failed != 0 )); then
    exit 1
fi
"$python" -u main_matrix.py collect
echo "Batch complete at $(date -Is)"
