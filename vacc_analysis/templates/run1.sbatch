#!/bin/bash
#SBATCH --partition=general
#SBATCH --account=pi-hyue2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8g
#SBATCH --time=12:00:00
set -euo pipefail
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
source /users/a/s/ashee/miniconda3/etc/profile.d/conda.sh
conda activate base
cd "$1"
shift
echo "START $(date) host=$(hostname) pwd=$(pwd) cmd: $*"
python3 -u "$@"
echo "END $(date)"
