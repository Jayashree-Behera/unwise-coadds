#!/bin/bash
#SBATCH -J coadd_ab
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -t 3:00:00
#SBATCH -o /global/homes/s/shreeb/WISE/Year1/background_correction/logs/ab_%j.out
#SBATCH -A desi

# Decisive A/B/C measurement: baseline, optimized at 16 threads, optimized at
# auto, run alternately on one node so every variant sees the same machine.
#
# Why interleaved: wall clock here is dominated by filesystem latency. The
# same code on the same tile measured one phase at 83 s and at 685 s on
# different days. Comparing runs that executed at different times measures
# the filesystem, not the code.
#
# Peak memory is sampled from the cgroup, which counts every process in the
# job. Slurm's MaxRSS is sampled only every ~30 s and misses short spikes,
# and the pipeline's own VmPeak line counts the parent only -- that is what
# made the optimized build look half as memory-hungry as it really is.

set -euo pipefail

TILE="${TILE:-1497p015}"
BAND="${BAND:-1}"
REPS="${REPS:-2}"

REF=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-baseline
OPT=/pscratch/sd/s/shreeb/shreeb/Dustin/unwise-coadds-optimize

module load python
conda activate wise_cosmo
export CROWDSOURCE_DIR="/pscratch/sd/s/shreeb/shreeb/crowdsource/crowdsource"
export UNWISE_META_DIR="/global/cfs/cdirs/desi/users/shreeb/WISE/metadata/neo11/"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

RESULTS=/tmp/ab_results.$$
: > "$RESULTS"

CG=/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/self/cgroup 2>/dev/null)
echo "=== A/B on $(hostname): tile=$TILE band=w$BAND reps=$REPS"
echo "=== baseline  $(git -C $REF rev-parse --short HEAD)"
echo "=== optimized $(git -C $OPT rev-parse --short HEAD)"
echo "=== cgroup    $CG (memory.current readable: $([ -r "$CG/memory.current" ] && echo yes || echo NO))"

run_one () {
    local label="$1" code="$2" tag="$3"; shift 3
    local out="/pscratch/sd/s/shreeb/shreeb/WISE/original_tiles/test_$tag"
    rm -rf "$out"; mkdir -p "$out"

    # Sample total memory of every process in the job while the run proceeds.
    local peakfile="/tmp/peak_$tag"; echo 0 > "$peakfile"
    ( while :; do
        if [ -r "$CG/memory.current" ]; then
            c=$(cat "$CG/memory.current" 2>/dev/null || echo 0)
            p=$(cat "$peakfile" 2>/dev/null || echo 0)
            if [ "${c:-0}" -gt "${p:-0}" ] 2>/dev/null; then echo "$c" > "$peakfile"; fi
        fi
        sleep 1
      done ) &
    local sampler=$!

    echo "### BEGIN $label  $(date +%T)"
    local t0=$SECONDS
    local rc=0
    python -u "$code/unwise_coadd.py" \
        --tile "$TILE" --band "$BAND" --outdir "$out" "$@" \
        --recover_warped --hi_lo_rej --no_output_masks --force \
        > "/tmp/ab_${tag}.log" 2>&1 || rc=$?
    local el=$((SECONDS-t0))

    kill "$sampler" 2>/dev/null || true
    wait "$sampler" 2>/dev/null || true

    local peak
    peak=$(awk '{printf "%.1f", $1/1073741824}' "$peakfile" 2>/dev/null || echo 0)
    echo "### END $label elapsed=${el}s peak_mem=${peak}GB rc=$rc"
    grep -h "took: Wall" "/tmp/ab_${tag}.log" || true
    printf "%s|%s|%s|%s\n" "$label" "$el" "$peak" "$rc" >> "$RESULTS"
}

for r in $(seq 1 "$REPS"); do
    run_one "BASELINE_t16_rep$r" "$REF" "ab_ref_r$r" --threads1 16
    run_one "OPT_t16_rep$r"      "$OPT" "ab_o16_r$r" --threads1 16
    run_one "OPT_auto_rep$r"     "$OPT" "ab_oau_r$r"
done

echo
echo "=== SUMMARY (tile $TILE band $BAND) ==="
printf "%-22s %10s %12s %6s\n" VARIANT WALL_s PEAK_MEM_GB RC
awk -F'|' '{printf "%-22s %10s %12s %6s\n", $1, $2, $3, $4}' "$RESULTS"
echo
echo "=== bit-exactness vs the baseline of the same rep ==="
B=/pscratch/sd/s/shreeb/shreeb/WISE/original_tiles
for r in $(seq 1 "$REPS"); do
  for v in o16 oau; do
    echo "--- rep$r $v"
    python "$OPT/tests/compare_outputs.py" "$B/test_ab_ref_r$r" "$B/test_ab_${v}_r$r" 2>&1 | tail -3
  done
done
date
