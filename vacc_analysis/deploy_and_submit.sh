#!/bin/bash
set -euo pipefail
ROOT=/users/a/s/ashee/Jamming/Active_Passive_Mixtures
LIB=$ROOT/analysis_support
STAMP=20260915b
HERE=$(cd "$(dirname "$0")" && pwd)
T1=$HERE/templates/run1.sbatch
T8=$HERE/templates/run8.sbatch

backup() {
  local f=$1
  if [[ -f $f && ! -f ${f}.bak_${STAMP} ]]; then
    cp "$f" "${f}.bak_${STAMP}"
    echo "backed up $f"
  fi
}

mkdir -p "$LIB" \
  "$ROOT/Fixed_Density/logs" \
  "$ROOT/Fixed_Size_Ratio/logs" \
  "$ROOT/Fixed_Number_Ratio/logs" \
  "$ROOT/Fixed_Number_Ratio/random_activation/logs"

cp "$HERE"/analysis_lib.py "$HERE"/species_dynamics.py "$HERE"/pair_metrics.py "$HERE"/viscosity_hb.py "$LIB/"

backup "$ROOT/Fixed_Density/shear_stress.py"
backup "$ROOT/Fixed_Density/shear_stress_distributions.py"
backup "$ROOT/Fixed_Density/shear_stress_fluctuations.py"
cp "$HERE"/Fixed_Density/shear_stress.py "$ROOT/Fixed_Density/"
cp "$HERE"/Fixed_Density/shear_stress_distributions.py "$ROOT/Fixed_Density/"
cp "$HERE"/Fixed_Density/shear_stress_fluctuations.py "$ROOT/Fixed_Density/"

backup "$ROOT/Fixed_Size_Ratio/stress_distributions.py"
backup "$ROOT/Fixed_Size_Ratio/stress_fluctuations.py"
cp "$HERE"/Fixed_Size_Ratio/stress_distributions.py "$ROOT/Fixed_Size_Ratio/"
cp "$HERE"/Fixed_Size_Ratio/stress_fluctuations.py "$ROOT/Fixed_Size_Ratio/"

submit1() {
  local name=$1 dir=$2 logfile=$3 shift 3
  sbatch --job-name="$name" \
    --output="$dir/logs/${logfile}-%j.out" \
    --error="$dir/logs/${logfile}-%j.err" \
    --chdir="$dir" \
    "$T1" "$@"
}

submit1dep() {
  local dep=$1 name=$2 dir=$3 logfile=$4 shift 4
  sbatch --dependency="afterok:${dep}" --job-name="$name" \
    --output="$dir/logs/${logfile}-%j.out" \
    --error="$dir/logs/${logfile}-%j.err" \
    --chdir="$dir" \
    --mem=4g --time=4:00:00 \
    "$T1" "$@"
}

submit8() {
  local name=$1 dir=$2 logfile=$3 shift 3
  sbatch --job-name="$name" \
    --output="$dir/logs/${logfile}-%j.out" \
    --error="$dir/logs/${logfile}-%j.err" \
    --chdir="$dir" \
    "$T8" "$@"
}

FD=$ROOT/Fixed_Density
FSR=$ROOT/Fixed_Size_Ratio
FNR=$ROOT/Fixed_Number_Ratio
RAND=$FNR/random_activation
SD=$LIB/species_dynamics.py
PM=$LIB/pair_metrics.py
HB=$LIB/viscosity_hb.py

echo "Submitting rheology + supporting analyses..."

J_FD_STRESS=$(sbatch --parsable --job-name=fd_stress \
  --output="$FD/logs/fd_stress-%j.out" --error="$FD/logs/fd_stress-%j.err" \
  "$T1" "$FD" shear_stress.py)
echo "fd_stress $J_FD_STRESS"

sbatch --job-name=fd_fluct --output="$FD/logs/fd_fluct-%j.out" --error="$FD/logs/fd_fluct-%j.err" "$T1" "$FD" shear_stress_fluctuations.py
sbatch --job-name=fd_pdf --mem=16g --output="$FD/logs/fd_pdf-%j.out" --error="$FD/logs/fd_pdf-%j.err" "$T1" "$FD" shear_stress_distributions.py
sbatch --dependency="afterok:${J_FD_STRESS}" --job-name=fd_yield --mem=4g --time=4:00:00 \
  --output="$FD/logs/fd_yield-%j.out" --error="$FD/logs/fd_yield-%j.err" "$T1" "$FD" heatmap_yield_stress.py
sbatch --dependency="afterok:${J_FD_STRESS}" --job-name=fd_hb --mem=4g --time=2:00:00 \
  --output="$FD/logs/fd_hb-%j.out" --error="$FD/logs/fd_hb-%j.err" "$T1" "$FD" "$HB" --indir data/shear_stress --outdir data/hb

sbatch --job-name=fsr_pdf --mem=16g --output="$FSR/logs/fsr_pdf-%j.out" --error="$FSR/logs/fsr_pdf-%j.err" "$T1" "$FSR" stress_distributions.py
sbatch --job-name=fsr_fluct --output="$FSR/logs/fsr_fluct-%j.out" --error="$FSR/logs/fsr_fluct-%j.err" "$T1" "$FSR" stress_fluctuations.py

sbatch --job-name=ap_hb --mem=4g --time=2:00:00 --output="$FNR/logs/ap_hb-%j.out" --error="$FNR/logs/ap_hb-%j.err" "$T1" "$FNR" "$HB" --indir data/shear_stress --outdir data/hb
sbatch --job-name=ap_r_hb --mem=4g --time=2:00:00 --output="$RAND/logs/ap_r_hb-%j.out" --error="$RAND/logs/ap_r_hb-%j.err" "$T1" "$RAND" "$HB" --indir data/shear_stress --outdir data/hb

sbatch --job-name=ap_dyn --output="$FNR/logs/ap_dyn-%j.out" --error="$FNR/logs/ap_dyn-%j.err" "$T8" \
  "$FNR" "$SD" --project "$FNR" --outdir data/species_dynamics --phis 0.68,0.69,0.70 --shears -6.0 --timeseries --nproc 8
sbatch --job-name=ap_pair --output="$FNR/logs/ap_pair-%j.out" --error="$FNR/logs/ap_pair-%j.err" "$T8" \
  "$FNR" "$PM" --project "$FNR" --outdir data/pair_metrics --phis 0.68,0.69,0.70 --shears -6.0 --save-rdf --nproc 8
sbatch --job-name=ap_r_dyn --output="$RAND/logs/ap_r_dyn-%j.out" --error="$RAND/logs/ap_r_dyn-%j.err" "$T8" \
  "$RAND" "$SD" --project "$RAND" --outdir data/species_dynamics --shears -6.0 --timeseries --nproc 8
sbatch --job-name=ap_r_pair --output="$RAND/logs/ap_r_pair-%j.out" --error="$RAND/logs/ap_r_pair-%j.err" "$T8" \
  "$RAND" "$PM" --project "$RAND" --outdir data/pair_metrics --shears -6.0 --save-rdf --nproc 8
sbatch --job-name=fd_dyn --output="$FD/logs/fd_dyn-%j.out" --error="$FD/logs/fd_dyn-%j.err" "$T8" \
  "$FD" "$SD" --project "$FD" --outdir data/species_dynamics --shears -6.0 --alphas 0.0,0.1,0.5,0.9,1.0 --timeseries --nproc 8
sbatch --job-name=fd_pair --output="$FD/logs/fd_pair-%j.out" --error="$FD/logs/fd_pair-%j.err" "$T8" \
  "$FD" "$PM" --project "$FD" --outdir data/pair_metrics --shears -6.0 --alphas 0.0,0.1,0.5,0.9,1.0 --save-rdf --nproc 8

echo
echo "Queue:"
squeue -u "$USER" -o "%.10i %.16j %.8T %.10M %R" | head -50
