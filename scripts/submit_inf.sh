#!/bin/bash

tag=${1:-pls_xlsr300m}
if (($#)); then shift; fi
if (($# == 0)); then
    set -- 19la 21la 21df librisevoc itw for sc dfadd diffssd mlaad_en decro_en 25df
fi
checkpoint=${CHECKPOINT:-}
submit_group() {
    local group=$1
    shift
    local checkpoint_args=()
    if [[ -n "$checkpoint" ]]; then
        checkpoint_args=(--checkpoint "$checkpoint")
    fi
    qsub -g "${gid:?Set gid to your Grid Engine group}" \
      -l "h_rt=${INFER_WALLTIME:-6:00:00}" \
      -o "scripts/log_inf_${tag}_${group}" -e "scripts/log_inf_${tag}_${group}_err" \
      scripts/test_inf.sh "$tag" "${checkpoint_args[@]}" --datasets "$@"
}

other_datasets=()
for testset in "$@"; do
    score_file="scores/${tag}/${testset}/score_fp.csv"
    # The evaluation creates the CSV header before writing any scores.
    if [[ -f "$score_file" ]] && awk 'NR > 1 && NF { found = 1; exit } END { exit !found }' "$score_file"; then
        printf 'Skipping %s: scores already exist in %s\n' "$testset" "$score_file"
        continue
    fi
    case "$testset" in
        21df|25df) submit_group "$testset" "$testset" || exit 1 ;;
        *) other_datasets+=("$testset") ;;
    esac
done

if (("${#other_datasets[@]}")); then
    submit_group other "${other_datasets[@]}" || exit 1
fi
