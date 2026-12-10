#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=qgpu_exp
#SBATCH --gpus=2
#SBATCH --time=00:07:00
set -euo pipefail

phase=${1:?start or finish}
image=${2:?absolute SIF path}
sha256=${3:?pinned SIF SHA-256}
source_root=$(pwd -P)
sha256sum --quiet -c source.sha256

module load "${OVLAB_APPTAINER_MODULE:-apptainer}"
if [[ -n ${OVLAB_PYTHON_MODULE:-} ]]; then
    module load "$OVLAB_PYTHON_MODULE"
fi
ovlab_python=${OVLAB_PYTHON:-python3}
"$ovlab_python" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else "OVLAB requires Python 3.10 or later")'
export PYTHONPATH="$source_root/benchctl:$source_root/core:$source_root/execution-sdk:$source_root/policy-sdk"
export PYTHONDONTWRITEBYTECODE=1
exec "$ovlab_python" "$source_root/leonardo-training-smoke.py" launch "$phase" "$image" "$sha256" \
    "$source_root/../evidence" --executable apptainer
