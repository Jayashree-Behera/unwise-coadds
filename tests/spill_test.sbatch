#!/bin/bash
#SBATCH -J coadd_spill
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 4:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/spill_%j.out
#SBATCH -A desi

# Does spilling round 1 to disk actually cut the peak, and is it free?
#
# The memory trace showed PHASE_round1 building up 41.2 GB and the run
# peaking at 47.6 GB in warp recovery -- all of it round-1 results waiting
# for round 2. Spilling writes each one to node-local disk instead. Two
# things have to hold: the output must be unchanged (pickling a numpy array
# round-trips exactly, but that is a claim until it is checked against real
# coadds), and the memory must actually fall by something like the 41 GB
# the trace attributes to round 1.
#
# Runs the optimized build at a fixed 8 workers with spilling off and on,
# interleaved on one node. 1869p121 has ~4k exposures, far below the 60k
# threshold, so UNWISE_SPILL=1 forces it on -- this measures the mechanism,
# not the trigger.
#
# The I/O cost is the thing to watch: each result is written once and read
# back two or three times, and if that shows up as wall-clock the threshold
# is set too low.

set -euo pipefail

TILE="${TILE:-1869p121}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"
THREADS="${THREADS:-8}"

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
SPILLDIR=/pscratch/sd/s/shreeb/shreeb/WISE/r1_spill
mkdir -p "$SPILLDIR"
export DESTRIPE_TIMING=10
unset UNWISE_META_CACHE || true

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS threads=$THREADS"
echo "=== optimized $(git -C $OPT rev-parse --short HEAD)"
df -h /tmp | tail -1
date

run_one () {
    local label="$1" tag="$2" spill="$3"
    local out="$OUTBASE/sp_$tag" exp="$EXPBASE/sp_$tag"
    rm -rf "$out" "$exp"; mkdir -p "$out" "$exp"
    echo "### BEGIN $label (spill=$spill) $(date +%T)"
    local rc=0
    # Spill to Lustre, NOT /tmp. Perlmutter compute nodes are diskless, so
    # /tmp is tmpfs and spilling there would keep every result in RAM while
    # looking like it had been written out.
    UNWISE_SPILL="$spill" UNWISE_SPILL_DIR="$SPILLDIR" \
    srun -N1 -n1 -c 256 --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$OPT/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --destripe --destripe-model-dir "$MODEL_DIR" \
        --destripe-release "$RELEASE" --destripe-atlas "$ATLAS" \
        --save-corrected-images "$exp" --force-bg \
        --threads1 "$THREADS" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/sp_${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc"
    grep -h "^spill:" "/tmp/sp_${tag}.log" || true
    # Nothing should be left behind in the spill directory.
    local leftover
    leftover=$(ls -d "$SPILLDIR"/unwise-r1-* 2>/dev/null | wc -l)
    echo "### leftover spill dirs: $leftover"
}

for r in $(seq 1 "$REPS"); do
    run_one "SNOSP_r$r" "nosp_r$r" 0
    run_one "SSPIL_r$r" "spil_r$r" 1
done

echo
echo "=== bit-exactness: spilled vs in-memory, same rep ==="
for r in $(seq 1 "$REPS"); do
    echo "--- rep$r coadd"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/sp_nosp_r$r" "$OUTBASE/sp_spil_r$r" 2>&1 | tail -3
    echo "--- rep$r exposures"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$EXPBASE/sp_nosp_r$r" "$EXPBASE/sp_spil_r$r" 2>&1 | tail -3
done

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%14,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-14s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^S(NOSP|SPIL)/ {printf "%-14s %10s %12s %12s\n",$2,$3,$4,$5}'
date
