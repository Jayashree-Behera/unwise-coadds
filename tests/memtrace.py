'''Record memory against time through a coadd, and say which phase owns the peak.

MaxRSS reports only the single highest point a job reached, which is why the
round-2 saving that cuts plain-mode peak memory by 25% is invisible under
--destripe: there the peak belongs to a different, taller phase, so lowering
round 2 does not move the maximum.

This samples the job's total memory every second while the pipeline runs,
timestamps every line the pipeline prints, and then reports the high-water
mark within each phase. That names the phase to attack rather than inferring
it from where the code allocates.

Memory comes from the cgroup, so it counts every worker process, not just the
parent. The parent's own VmPeak is what made the optimized build look half as
memory-hungry as it really is.
'''
from __future__ import print_function

import os
import subprocess
import sys
import threading
import time

INTERVAL = float(os.environ.get('MEMTRACE_INTERVAL', '1.0'))


def cgroup_file():
    '''Path to this process's cgroup memory.current, or None.'''
    try:
        with open('/proc/self/cgroup') as f:
            for line in f:
                parts = line.strip().split(':')
                if parts[0] == '0':
                    p = '/sys/fs/cgroup' + parts[2] + '/memory.current'
                    if os.path.exists(p):
                        return p
    except Exception:
        pass
    return None


def read_mem(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except Exception:
        return None


def main():
    if len(sys.argv) < 2:
        print('usage: memtrace.py <command...>', file=sys.stderr)
        return 2
    cmd = sys.argv[1:]

    cg = cgroup_file()
    if cg is None:
        print('memtrace: no cgroup memory.current; cannot sample', file=sys.stderr)
        return 2
    print('memtrace: sampling', cg, 'every', INTERVAL, 's')

    samples = []   # (t, bytes)
    lines = []     # (t, text)
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            m = read_mem(cg)
            if m is not None:
                samples.append((time.time(), m))
            stop.wait(INTERVAL)

    th = threading.Thread(target=sampler)
    th.daemon = True
    th.start()

    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, bufsize=1,
                            universal_newlines=True)
    for line in proc.stdout:
        lines.append((time.time(), line.rstrip('\n')))
    rc = proc.wait()
    stop.set()
    th.join(timeout=5)
    t1 = time.time()

    print('memtrace: command exited %d after %.1f s, %d samples, %d lines'
          % (rc, t1 - t0, len(samples), len(lines)))
    if not samples:
        return rc

    # Phase intervals from the ENTER/EXIT markers.
    phases = []
    opening = {}
    for t, text in lines:
        if '[memtrace]' not in text:
            continue
        parts = text.split()
        i = parts.index('[memtrace]')
        try:
            ts, event, name = float(parts[i + 1]), parts[i + 2], parts[i + 3]
        except (IndexError, ValueError):
            continue
        if event == 'ENTER':
            opening.setdefault(name, []).append(ts)
        elif event == 'EXIT' and opening.get(name):
            phases.append((name, opening[name].pop(), ts))

    gb = 1073741824.0
    peak_t, peak_m = max(samples, key=lambda s: s[1])
    base = samples[0][1]

    print()
    print('=== peak %.1f GB at t=%.1f s (start %.1f GB)'
          % (peak_m / gb, peak_t - t0, base / gb))

    if phases:
        print()
        print('=== high-water mark within each phase')
        print('%-24s %8s %10s %10s' % ('PHASE', 'DUR_s', 'PEAK_GB', 'RISE_GB'))
        rows = []
        for name, a, b in phases:
            inside = [m for t, m in samples if a <= t <= b]
            if not inside:
                continue
            start = [m for t, m in samples if t <= a]
            s0 = start[-1] if start else inside[0]
            rows.append((name, b - a, max(inside) / gb,
                         (max(inside) - s0) / gb))
        # Largest peak first: that is the mountain that sets MaxRSS.
        for name, dur, pk, rise in sorted(rows, key=lambda r: -r[2]):
            print('%-24s %8.1f %10.1f %10.1f' % (name, dur, pk, rise))
        owner = max(rows, key=lambda r: r[2])
        print()
        print('=== the peak belongs to: %s (%.1f GB)' % (owner[0], owner[2]))
    else:
        print('(no PHASE markers; set UNWISE_TIMING and UNWISE_TIMING_TRACE)')

    print()
    print('=== what the pipeline was printing around the peak')
    near = [(t, s) for t, s in lines if abs(t - peak_t) < 6.0
            and '[memtrace]' not in s]
    for t, s in near[-12:]:
        print('  %7.1f s  %s' % (t - t0, s[:140]))

    print()
    print('=== memory over time (every ~5%% of the run)')
    n = len(samples)
    for i in range(0, n, max(1, n // 20)):
        t, m = samples[i]
        before = [s for ts, s in lines if ts <= t and '[memtrace]' not in s]
        ctx = before[-1][:90] if before else ''
        bar = '#' * int(40.0 * m / peak_m)
        print('  %7.1f s %6.1f GB |%-40s| %s' % (t - t0, m / gb, bar, ctx))

    trace_out = os.environ.get('MEMTRACE_OUT')
    if trace_out:
        with open(trace_out, 'w') as f:
            for t, m in samples:
                f.write('%.3f %d\n' % (t - t0, m))
        print('\nwrote raw trace to', trace_out)
    return rc


if __name__ == '__main__':
    sys.exit(main())
