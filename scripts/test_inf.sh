#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=6:00:00

repo_dir=${SGE_O_WORKDIR:-$PWD}
source ~/.bashrc
conda activate PLS || exit 1
cd -- "$repo_dir" || exit 1

modelname=${1:?Usage: test_inf.sh MODEL [--checkpoint PATH] --datasets DATASET ...}
shift
checkpoint=
if [[ ${1:-} == --checkpoint ]]; then
    checkpoint=${2:?Checkpoint path required}
    shift 2
fi
if [[ ${1:-} == --datasets ]]; then
    shift
    : "${1:?Dataset required}"
    datasets=("$@")
else
    # Preserve direct calls using MODEL DATASET [CHECKPOINT].
    datasets=("${1:?Dataset required}")
    checkpoint=${2:-$checkpoint}
fi
run="results/${modelname}"
config="config_${modelname}.yaml"
if [[ -f "$run/config.yaml" ]]; then
    config="$run/config.yaml"
    if [[ -z $checkpoint ]]; then
        checkpoint=$(cat "$run/best_checkpoint.txt") || exit 1
    fi
fi

date
python evaluate_datasets.py --config "$config" \
  --checkpoint "${checkpoint:-$run/model_weights.pt}" \
  --datasets "${datasets[@]}" \
  --output-root "scores/${modelname}"
status=$?
date
exit "$status"
