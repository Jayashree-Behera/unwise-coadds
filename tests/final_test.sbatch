#!/bin/bash
#SBATCH -J coadd_final
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 3:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/final_%j.out
#SBATCH -A desi

# Final before/after measurement.
#
# Both variants run with the SAME thread count (--threads1 16), so the only
# difference measured is the code itself -- no thread-count tuning.
#
# Each run is a separate srun step, so Slurm reports Elapsed, TotalCPU and
# MaxRSS per run. TotalCPU from Slurm counts every process in the step,
# including pool workers that are killed rather than reaped; the pipeline's
# own "CPU:" log line misses those and under-reports by ~4x, which is what
# made the optimized build look cheaper on CPU than it is.
#
# --acctg-freq=task=1 samples memory every second. The default ~30 s sampling
# walks straight past short allocation spikes.
#
# Runs alternate baseline/optimized on one node so both see the same
# filesystem. Measured separately, this tile's lookup phase has ranged from
# 83 s to 685 s for identical code, which swamps any real difference.

set -euo pipefail

TILE="${TILE:-1497p015}"
BAND="${BAND:-1}"
REPS="${REPS:-3}"
THREADS="${THREADS:-16}"

REF=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-baseline
OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize
PY=/pscratch/sd/s/shreeb/anaconda3/envs/wise_cosmo/bin/python
OUTBASE=/pscratch/sd/s/shreeb/shreeb/WISE/original_tiles

export CROWDSOURCE_DIR="/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource"
export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS threads=$THREADS"
echo "=== baseline  $(git -C $REF rev-parse --short HEAD)"
echo "=== optimized $(git -C $OPT rev-parse --short HEAD)"
echo "=== both variants use --threads1 $THREADS"
date

run_one () {
    local label="$1" code="$2" tag="$3"
    local out="$OUTBASE/test_$tag"
    rm -rf "$out"; mkdir -p "$out"
    echo "### BEGIN $label $(date +%T)"
    local rc=0
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --threads1 "$THREADS" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/final_${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc"
    tail -3 "/tmp/final_${tag}.log" || true
}

for r in $(seq 1 "$REPS"); do
    run_one "REF_r$r" "$REF" "fin_ref_r$r"
    run_one "OPT_r$r" "$OPT" "fin_opt_r$r"
done

echo
echo "=== bit-exactness: optimized vs baseline, same rep ==="
for r in $(seq 1 "$REPS"); do
    echo "--- rep$r"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/test_fin_ref_r$r" "$OUTBASE/test_fin_opt_r$r" 2>&1 | tail -4
done

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30   # let the accounting database catch up with the final step
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%12,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-12s %10s %10s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^(REF|OPT)_r/ {printf "%-12s %10s %10s %12s\n",$2,$3,$4,$5}'
date
