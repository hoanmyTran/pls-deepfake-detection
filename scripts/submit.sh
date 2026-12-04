#!/bin/bash

tag=${1:-pls_xlsr300m}
walltime=${2:-12:00:00}
qsub -g "${gid:?Set gid to your Grid Engine group}" \
  -l "h_rt=$walltime" \
  -o "scripts/log_${tag}" -e "scripts/log_${tag}_err" scripts/test_run.sh "$tag"
