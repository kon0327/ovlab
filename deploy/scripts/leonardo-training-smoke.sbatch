#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --gres=gpu:2
#SBATCH --mem=24G
#SBATCH --time=00:07:00
set -euo pipefail

phase=${1:?start or finish}
image=${2:?absolute SIF path}
sha256=${3:?pinned SIF SHA-256}
source_root=$(pwd -P)
sha256sum --quiet -c source.sha256
module load python/3.11.7
export PYTHONPATH="$source_root/benchctl:$source_root/core:$source_root/execution-sdk:$source_root/policy-sdk"
export PYTHONDONTWRITEBYTECODE=1
exec python "$source_root/leonardo-training-smoke.py" launch "$phase" "$image" "$sha256" "$source_root/../evidence" \
    --world-size "${4:-2}"
