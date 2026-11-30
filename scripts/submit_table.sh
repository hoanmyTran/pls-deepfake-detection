#!/bin/bash
set -e

table=$1
stage=${2:-train}
walltime=${3:-12:00:00}
case "$stage" in
    train|infer) ;;
    *) echo "Usage: submit_table_NN.sh [train [HH:MM:SS] | infer]" >&2; exit 2 ;;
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
        bash scripts/submit_inf.sh "$tag" "${selected[@]}"
    fi
done <<< "$runs"
