#!/bin/bash
#SBATCH --partition=general
#SBATCH --account=pi-hyue2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32g
#SBATCH --time=24:00:00
set -euo pipefail
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONPATH=/users/a/s/ashee/Jamming/Active_Passive_Mixtures/analysis_support:${PYTHONPATH:-}
source /users/a/s/ashee/miniconda3/etc/profile.d/conda.sh
conda activate base
cd "$1"
shift
echo "START $(date) host=$(hostname) pwd=$(pwd) cmd: $*"
python3 -u "$@"
echo "END $(date)"
