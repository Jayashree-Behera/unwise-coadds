#!/bin/bash
#SBATCH -J coadd_destripe_ab
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 8:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/dstr_%j.out
#SBATCH -A desi

# Destripe-mode before/after. Same structure as the plain-mode test:
# both variants at a constant --threads1 16, interleaved on one node,
# one srun step per run so Slurm reports Elapsed/TotalCPU/MaxRSS per run.
#
# Fairness: each run gets its OWN --save-corrected-images directory and
# --force-bg, so no run can reuse the corrected exposures another run
# produced. Using --destripe-cache here would make whichever variant ran
# second look artificially fast.
#
# Order is REF,OPT,REF,OPT so a complete pair exists even if the walltime
# limit cuts the job short.

set -euo pipefail

TILE="${TILE:-1869p121}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"
THREADS="${THREADS:-16}"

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

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS threads=$THREADS MODE=destripe"
echo "=== baseline  $(git -C $REF rev-parse --short HEAD)"
echo "=== optimized $(git -C $OPT rev-parse --short HEAD)"
date

run_one () {
    local label="$1" code="$2" tag="$3"
    local out="$OUTBASE/dstr_$tag" exp="$EXPBASE/dstr_$tag"
    rm -rf "$out" "$exp"; mkdir -p "$out" "$exp"
    echo "### BEGIN $label $(date +%T)"
    local rc=0
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --destripe \
        --destripe-model-dir "$MODEL_DIR" \
        --destripe-release "$RELEASE" \
        --destripe-atlas "$ATLAS" \
        --save-corrected-images "$exp" \
        --force-bg \
        --threads1 "$THREADS" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/dstr_${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc"
    tail -4 "/tmp/dstr_${tag}.log" || true
}

for r in $(seq 1 "$REPS"); do
    run_one "DREF_r$r" "$REF" "ref_r$r"
    run_one "DOPT_r$r" "$OPT" "opt_r$r"
done

echo
echo "=== bit-exactness: optimized vs baseline, same rep ==="
for r in $(seq 1 "$REPS"); do
    echo "--- rep$r coadd"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/dstr_ref_r$r" "$OUTBASE/dstr_opt_r$r" 2>&1 | tail -4
    echo "--- rep$r corrected exposures"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$EXPBASE/dstr_ref_r$r" "$EXPBASE/dstr_opt_r$r" 2>&1 | tail -4
done

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%12,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-12s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^D(REF|OPT)_r/ {printf "%-12s %10s %12s %12s\n",$2,$3,$4,$5}'
date
