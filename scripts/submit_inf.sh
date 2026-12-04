#!/bin/bash

tag=${1:-pls_xlsr300m}
if (($#)); then shift; fi
if (($# == 0)); then
    set -- 19la 21la 21df librisevoc itw for sc dfadd diffssd mlaad_en decro_en 25df
fi
checkpoint=${CHECKPOINT:-}
for testset in "$@"; do
    score_file="scores/${tag}/${testset}/score_fp.csv"
    # The evaluation creates the CSV header before writing any scores.
    if [[ -f "$score_file" ]] && awk 'NR > 1 && NF { found = 1; exit } END { exit !found }' "$score_file"; then
        printf 'Skipping %s: scores already exist in %s\n' "$testset" "$score_file"
        continue
    fi
    qsub -g "${gid:?Set gid to your Grid Engine group}" \
      -o "scripts/log_inf_${tag}_${testset}" -e "scripts/log_inf_${tag}_${testset}_err" \
      scripts/test_inf.sh "$tag" "$testset" "$checkpoint" || exit 1
done
