#!/bin/bash
#SBATCH -J coadd_t8
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 6:00:00
#SBATCH --acctg-freq=task=1
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/t8_%j.out
#SBATCH -A desi

# baseline@8 vs optimized@8, destripe, 2 reps.
#
# A previous attempt at this comparison failed with a 408-frame discrepancy
# that turned out to be environmental: l1b_dirs.yml had "missing:" as a
# RELATIVE path, so the L1b download cache resolved against each build's
# working directory and the two builds saw different frame sets. The yaml
# now carries an absolute path. Two defences remain here:
#
#   1. both builds run from the same fixed CWD, so any relative path left in
#      the config still resolves identically for both;
#   2. the frame tables are compared directly, so a frame-count divergence is
#      reported as such instead of surfacing as an unexplained pixel diff.
#
# Per-run logs go to scratch. The earlier run wrote them to /tmp, which on
# Perlmutter is node-local tmpfs, so the evidence vanished with the job.

set -euo pipefail

TILE="${TILE:-1869p121}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"
THREADS="${THREADS:-8}"

REF=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-baseline
OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize
PY=/pscratch/sd/s/shreeb/anaconda3/envs/wise_cosmo/bin/python

MODEL_DIR="/global/cfs/cdirs/cosmo/data/unwise/neo8/unwise-catalog/mod/"
ATLAS="/pscratch/sd/s/shreeb/shreeb/unwise_psf/py/unwise_psf/data/astrom-atlas.fits"
RELEASE="neo11"
OUTBASE=/pscratch/sd/s/shreeb/shreeb/WISE/corrected_tiles
EXPBASE=/pscratch/sd/s/shreeb/shreeb/WISE/corrected_exposures_formatted
LOGDIR=/pscratch/sd/s/shreeb/shreeb/WISE/t8_logs/$SLURM_JOB_ID
mkdir -p "$LOGDIR"

# Fixed CWD for both builds: a relative path in the config must not be able
# to hand the two builds different inputs.
RUNDIR=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds
cd "$RUNDIR"

export CROWDSOURCE_DIR="/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource"
export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg
export DESTRIPE_TIMING=10
unset UNWISE_META_CACHE || true

echo "=== node=$(hostname) tile=$TILE band=w$BAND reps=$REPS threads=$THREADS MODE=destripe"
echo "=== baseline $(git -C $REF rev-parse --short HEAD) | optimized $(git -C $OPT rev-parse --short HEAD)"
echo "=== cwd=$RUNDIR  logs=$LOGDIR"
echo "=== l1b 'missing' dir: $(grep '^missing' $UNWISE_META_DIR/l1b_dirs.yml)"
date

run_one () {
    local label="$1" code="$2" tag="$3" th="$4"
    local out="$OUTBASE/sw_$tag" exp="$EXPBASE/sw_$tag"
    rm -rf "$out" "$exp"; mkdir -p "$out" "$exp"
    echo "### BEGIN $label (threads=$th) $(date +%T)"
    local rc=0
    srun -N1 -n1 -c 256 --chdir="$RUNDIR" --job-name="$label" --acctg-freq=task=1 \
        "$PY" -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" \
        --destripe --destripe-model-dir "$MODEL_DIR" \
        --destripe-release "$RELEASE" --destripe-atlas "$ATLAS" \
        --save-corrected-images "$exp" --force-bg \
        --threads1 "$th" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "$LOGDIR/${tag}.log" 2>&1 || rc=$?
    echo "### END   $label $(date +%T) rc=$rc  frames_not_found=$(grep -c 'Not found' "$LOGDIR/${tag}.log" || true)"
}

for r in $(seq 1 "$REPS"); do
    run_one "SREF08_r$r" "$REF" "ref08_r$r" "$THREADS"
    run_one "SOPT08_r$r" "$OPT" "opt08_r$r" "$THREADS"
done

echo
echo "=== FRAME TABLE CHECK (did both builds see the same exposures?) ==="
"$PY" - "$OUTBASE" "$REPS" <<'PYEOF'
import glob, os, sys
import fitsio, numpy as np
outbase, reps = sys.argv[1], int(sys.argv[2])
def frames(tag):
    p = glob.glob(os.path.join(outbase, 'sw_' + tag, '*', '*', '*frames*.fits'))
    return fitsio.read(p[0]) if p else None
tags = [t + '08_r%d' % r for r in range(1, reps + 1) for t in ('ref', 'opt')]
used = {}
for t in tags:
    f = frames(t)
    used[t] = None if f is None else int((f['use'] != 0).sum())
    print('%-12s use=%s' % (t, used[t]))
vals = {v for v in used.values() if v is not None}
print('VERDICT:', 'all runs saw the same frame count'
      if len(vals) == 1 else '*** FRAME COUNTS DIVERGE %s ***' % sorted(vals))
PYEOF

echo
echo "=== bit-exactness: optimized vs baseline, same rep ==="
for r in $(seq 1 "$REPS"); do
    echo "--- rep$r coadd"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/sw_ref08_r$r" "$OUTBASE/sw_opt08_r$r" 2>&1 | tail -3 || true
    echo "--- rep$r exposures"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$EXPBASE/sw_ref08_r$r" "$EXPBASE/sw_opt08_r$r" 2>&1 | tail -3 || true
done

echo
echo "=== self-consistency: each build against its own other rep ==="
if [ "$REPS" -ge 2 ]; then
  for v in ref08 opt08; do
    echo "--- $v rep1 vs rep2"
    "$PY" "$OPT/tests/compare_outputs.py" \
        "$OUTBASE/sw_${v}_r1" "$OUTBASE/sw_${v}_r2" 2>&1 | tail -3 || true
  done
fi

echo
echo "=== PER-RUN ACCOUNTING (Slurm, 1 s sampling) ==="
sleep 30
sacct -j "$SLURM_JOB_ID" -o JobID%20,JobName%14,Elapsed,TotalCPU,MaxRSS%12 -P \
  | awk -F'|' 'NR==1{printf "%-14s %10s %12s %12s\n","RUN","ELAPSED","TOTALCPU","MAXRSS";next}
               $2 ~ /^S(REF|OPT)/ {printf "%-14s %10s %12s %12s\n",$2,$3,$4,$5}'
date
