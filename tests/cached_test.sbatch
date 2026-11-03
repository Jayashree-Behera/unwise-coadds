#!/bin/bash
#SBATCH -J coadd_cached
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 3:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/cached_%j.out
#SBATCH -A desi

# Plain-mode before/after with the metadata cache enabled.
#
# Three variants, all at a constant --threads1 16, interleaved on one node:
#   REF  - baseline
#   OPT  - optimized, no metadata cache
#   OPC  - optimized, UNWISE_META_CACHE pointed at scratch
#
# OPC is run twice per rep. The first populates the cache and pays a ~3%
# penalty for writing it; the second is the steady state a production run
# over many tiles would see, since every tile reads the same metadata.
# Reporting only the warm number would overstate a single-tile run, and
# only the cold number would understate a survey.

set -euo pipefail

TILE="${TILE:-1497p015}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"
THREADS="${THREADS:-16}"

REF=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-baseline
OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize
PY=/pscratch/sd/s/shreeb/anaconda3/envs/wise_cosmo/bin/python
OUTBASE=/pscratch/sd/s/shreeb/shreeb/WISE/original_tiles
CACHE="${CACHE_DIR:-/pscratch/sd/s/shreeb/shreeb/WISE/metadata_cache}"

export CROWDSOURCE_DIR="/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource"
export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS threads=$THREADS"
echo "=== baseline  $(git -C $REF rev-parse --short HEAD)"
echo "=== optimized $(git -C $OPT rev-parse --short HEAD)"
echo "=== cache     $CACHE"
# Start cold so the first OPC run's populate cost is visible rather than
# inherited from an earlier experiment.
rm -rf "$CACHE"; mkdir -p "$CACHE"
date

run_one () {
    local label="$1" code="$2" tag="$3" usecache="$4"
    local out="$OUTBASE/test_$tag"
    rm -rf "$out"; mkdir -p "$out"
    echo "### BEGIN $label $(date +%T)"
    local rc=0
    if [ "$usecache" = yes ]; then export UNWISE_META_CACHE="$CACHE"
    else unset UNWISE_META_CACHE || true; fi
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --threads1 "$THREADS" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/cch_${tag}.log" 2>&1 || rc=$?
    unset UNWISE_META_CACHE || true
    echo "### END   $label $(date +%T) rc=$rc"
    grep -h "took: Wall" "/tmp/cch_${tag}.log" || true
}

for r in $(seq 1 "$REPS"); do
    run_one "REF_r$r"      "$REF" "cch_ref_r$r"  no
    run_one "OPT_r$r"      "$OPT" "cch_opt_r$r"  no
    run_one "OPCcold_r$r"  "$OPT" "cch_opc_r$r"  yes
    run_one "OPCwarm_r$r"  "$OPT" "cch_opw_r$r"  yes
done

echo
echo "=== bit-exactness vs baseline of the same rep ==="
for r in $(seq 1 "$REPS"); do
    for v in opt opc opw; do
        echo "--- rep$r $v"
        "$PY" "$OPT/tests/compare_outputs.py" \
            "$OUTBASE/test_cch_ref_r$r" "$OUTBASE/test_cch_${v}_r$r" 2>&1 | tail -3
    done
done

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%14,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-14s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^(REF|OPT|OPC)/ {printf "%-14s %10s %12s %12s\n",$2,$3,$4,$5}'
du -sh "$CACHE" 2>/dev/null || true
date
