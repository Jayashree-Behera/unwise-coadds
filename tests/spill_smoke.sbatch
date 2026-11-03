#!/bin/bash
#SBATCH -J spill_smoke
#SBATCH -q debug
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 00:25:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/smoke_%j.out
#SBATCH -A desi

# Cheap check that the spill path runs at all before spending hours on it.
#
# Plain mode on the small tile, one rep each way. This cannot say much about
# memory -- a 4k-exposure plain run peaks around 16 GB, not 42 -- but it
# will catch a crash, an unpicklable result or an output difference in
# minutes instead of after a long destripe run.

set -euo pipefail

TILE="${TILE:-1497p015}"
BAND="${BAND:-1}"
THREADS="${THREADS:-8}"

OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize
PY=/pscratch/sd/s/shreeb/anaconda3/envs/wise_cosmo/bin/python
OUTBASE=/pscratch/sd/s/shreeb/shreeb/WISE/corrected_tiles

export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
SPILLDIR=/pscratch/sd/s/shreeb/shreeb/WISE/r1_spill
mkdir -p "$SPILLDIR"
unset UNWISE_META_CACHE || true

echo "=== node=$(hostname) tile=$TILE band=w$BAND threads=$THREADS"
date

run_one () {
    local label="$1" tag="$2" spill="$3"
    local out="$OUTBASE/sm_$tag"
    rm -rf "$out"; mkdir -p "$out"
    echo "### BEGIN $label (spill=$spill) $(date +%T)"
    local rc=0
    UNWISE_SPILL="$spill" UNWISE_SPILL_DIR="$SPILLDIR" \
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$OPT/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --threads1 "$THREADS" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/sm_${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc"
    if [ "$rc" != 0 ]; then
        echo "--- tail of failing log ---"
        tail -40 "/tmp/sm_${tag}.log"
    fi
    grep -h "^spill:\|spilling results" "/tmp/sm_${tag}.log" || echo "(no spill lines)"
    echo "### leftover spill dirs: $(ls -d $SPILLDIR/unwise-r1-* 2>/dev/null | wc -l)"
}

run_one "MNOSP" "nosp" 0
run_one "MSPIL" "spil" 1

echo
echo "=== bit-exactness: spilled vs in-memory ==="
"$PY" "$OPT/tests/compare_outputs.py" \
    "$OUTBASE/sm_nosp" "$OUTBASE/sm_spil" 2>&1 | tail -5

echo
echo "=== PER-RUN ACCOUNTING ==="
sleep 20
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%14,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-10s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^M(NOSP|SPIL)/ {printf "%-10s %10s %12s %12s\n",$2,$3,$4,$5}'
date
