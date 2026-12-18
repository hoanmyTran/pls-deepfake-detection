#!/bin/bash
set -e

table=$1
stage=${2:-train}
case "$stage" in
    train) walltime=${3:-12:00:00} ;;
    infer) walltime=${3:-${INFER_WALLTIME:-6:00:00}} ;;
    *) echo "Usage: submit_table.sh TABLE [train|infer] [HH:MM:SS]" >&2; exit 2 ;;
esac

runs=$(conda run -n PLS python scripts/paper_tables.py "$table" "$stage")
if [[ -z $runs ]]; then
    echo "No $stage jobs to submit for Table $table." >&2
    exit 0
fi

while read -r tag datasets; do
    if [[ $stage == train ]]; then
        bash scripts/submit.sh "$tag" "$walltime"
    else
        read -r -a selected <<< "$datasets"
        INFER_WALLTIME="$walltime" bash scripts/submit_inf.sh "$tag" "${selected[@]}"
    fi
done <<< "$runs"
