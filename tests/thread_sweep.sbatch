#!/bin/bash
#SBATCH -J coadd_sweep
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 5:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/sweep_%j.out
#SBATCH -A desi

# How many workers are actually worth using?
#
# Destripe mode keeps only ~7 of 128 cores busy, yet the optimized build
# spends 3-26% more total CPU than the baseline. That extra is coordination
# overhead: forking workers and shipping data to them. If 16 workers are
# past the useful point, fewer should keep most of the wall-clock gain and
# give back most of the CPU.
#
# Sweeps the optimized build at 4, 8 and 16 workers against the baseline at
# 16, interleaved on one node, two reps. Two reps matter because the same
# configuration measured +26% and +3% CPU on consecutive runs -- a single
# rep here would be noise.
#
# The metadata cache is deliberately left off so this isolates the effect of
# worker count alone.

set -euo pipefail

TILE="${TILE:-1869p121}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"

REF=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-baseline
OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize
PY=/pscratch/sd/s/shreeb/anaconda3/envs/wise_cosmo/bin/python

MODEL_DIR="/global/cfs/cdirs/cosmo/data/unwise/neo8/unwise-catalog/mod/"
ATLAS="/pscratch/sd/s/shreeb/shreeb/unwise_psf/py/unwise_psf/data/astrom-atlas.fits"
RELEASE="neo11"
OUTBASE=/pscratch/sd/s/shreeb/shreeb/WISE/corrected_tiles
EXPBASE=/pscratch/sd/s/shreeb/shreeb/WISE/corrected_exposures_formatted

export CROWDSOURCE_DIR="/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource"
export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export DESTRIPE_TIMING=10
unset UNWISE_META_CACHE || true

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS MODE=destripe"
echo "=== baseline $(git -C $REF rev-parse --short HEAD) | optimized $(git -C $OPT rev-parse --short HEAD)"
date

run_one () {
    local label="$1" code="$2" tag="$3" th="$4"
    local out="$OUTBASE/sw_$tag" exp="$EXPBASE/sw_$tag"
    rm -rf "$out" "$exp"; mkdir -p "$out" "$exp"
    echo "### BEGIN $label (threads=$th) $(date +%T)"
    local rc=0
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --destripe --destripe-model-dir "$MODEL_DIR" \
        --destripe-release "$RELEASE" --destripe-atlas "$ATLAS" \
        --save-corrected-images "$exp" --force-bg \
        --threads1 "$th" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/sw_${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc"
}

for r in $(seq 1 "$REPS"); do
    run_one "SREF16_r$r" "$REF" "ref16_r$r" 16
    run_one "SOPT04_r$r" "$OPT" "opt04_r$r"  4
    run_one "SOPT08_r$r" "$OPT" "opt08_r$r"  8
    run_one "SOPT16_r$r" "$OPT" "opt16_r$r" 16
done

echo
echo "=== bit-exactness vs baseline of the same rep (coadds + exposures) ==="
for r in $(seq 1 "$REPS"); do
  for v in opt04 opt08 opt16; do
    echo "--- rep$r $v coadd"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/sw_ref16_r$r" "$OUTBASE/sw_${v}_r$r" 2>&1 | tail -3
    echo "--- rep$r $v exposures"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$EXPBASE/sw_ref16_r$r" "$EXPBASE/sw_${v}_r$r" 2>&1 | tail -3
  done
done

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%14,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-14s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^S(REF|OPT)/ {printf "%-14s %10s %12s %12s\n",$2,$3,$4,$5}'
date
