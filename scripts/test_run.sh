#!/bin/bash
#$ -cwd
#$ -l gpu_1=1
#$ -l h_rt=12:00:00

repo_dir=${SGE_O_WORKDIR:-$PWD}
source ~/.bashrc
conda activate PLS || exit 1
cd -- "$repo_dir" || exit 1

modelname=${1:?Usage: test_run.sh MODEL}
run="results/${modelname}"
if [[ -f "$run/config.yaml" ]]; then
    python main.py --config "$run/config.yaml" --best-checkpoint-file "$run/best_checkpoint.txt"
else
    python main.py --config "config_${modelname}.yaml"
fi
