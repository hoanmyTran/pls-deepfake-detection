#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=6:00:00

repo_dir=${SGE_O_WORKDIR:-$PWD}
source ~/.bashrc
conda activate PLS || exit 1
cd -- "$repo_dir" || exit 1

modelname=${1:?Usage: test_inf.sh MODEL DATASET [CHECKPOINT]}
testset=${2:?Dataset required}
run="results/${modelname}"
config="config_${modelname}.yaml"
checkpoint=${3:-}
if [[ -f "$run/config.yaml" ]]; then
    config="$run/config.yaml"
    if [[ -z $checkpoint ]]; then
        checkpoint=$(cat "$run/best_checkpoint.txt") || exit 1
    fi
fi

date
python evaluate_datasets.py --config "$config" \
  --checkpoint "${checkpoint:-$run/model_weights.pt}" \
  --datasets "$testset" \
  --output-root "scores/${modelname}" 
date
