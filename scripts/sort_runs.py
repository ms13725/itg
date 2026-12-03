#!/usr/bin/env python3
"""
Sort finished runs into runs/success/ and runs/fail/ by how close the final aspect ratio and mean iota are to their
targets.

Each run (t<N>_qs/ or t<N>_noqs/) is judged on its own:
    fail     no wout_final.nc, no residuals, or no valid evaluation in the last continuation stage
    success  at the lowest-objective evaluation of the last stage, |aspect - target| / target <= --aspect-tol
             and |iota - target| / |target| <= --iota-tol
    fail     otherwise
and moved to runs/<success|fail>/<optim-* folder name>/<run>/, together with its own optim_<jobid>_<task>.out/.err
logs. Each destination sweep folder gets a copy of run_params.txt (written if the sweep predates it) and of any
replot_*.out/.err logs, and each moved run gets a sort_result.txt with the numbers behind its verdict. The original
optim-* folder is removed once it's empty.

With --resort, already-sorted sweep halves (runs/success/optim-*, runs/fail/optim-*) are judged again, e.g. with new
tolerances: a run whose verdict is unchanged stays put and only its sort_result.txt is rewritten; a run whose verdict
changed moves to the other side. A half left with no runs is removed.

Targets come from run_params.txt, or from the folder name and logs for older sweeps (same as replot_runs.py). Sweeps
with jobs still in squeue are skipped. Everything is checked before anything moves. Standard library only, so it
runs with the login node's python3.

Usage: python3 scripts/sort_runs.py <optim_dir> [<optim_dir> ...] [--resort] [--dry-run] [--aspect-tol X] [--iota-tol X]
       python3 scripts/sort_runs.py --all [--resort] [--dry-run] [--aspect-tol X] [--iota-tol X]
"""

import argparse
import csv
import getpass
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from replot_runs import RUNS_DIR, label, params_from_file, params_from_name_and_logs

ASPECT_TOL = 0.05  # relative error allowed in the final aspect ratio
IOTA_TOL = 0.10    # relative error allowed in the final mean iota

JOB_LOG_RE = re.compile(r'^(?:optim|replot)_(\d+)')
SWEEP_FILES = ['run_params.txt', 'replot_*.out', 'replot_*.err']  # copied to each destination sweep folder
VERDICTS = ('success', 'fail')


def side_of(optim_dir):
    """'success' or 'fail' for a sorted sweep half, 'unsorted' for a folder directly in runs/."""
    return optim_dir.parent.name if optim_dir.parent.name in VERDICTS else 'unsorted'


def running_job_ids():
    """Return the user's queued/running Slurm job IDs (array parents), or None if squeue isn't available."""
    try:
        result = subprocess.run(['squeue', '-h', '-u', getpass.getuser(), '-o', '%A'],
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return set(result.stdout.split())


def sweep_job_ids(optim_dir):
    """Job IDs that wrote logs into an optim-* folder."""
    matches = (JOB_LOG_RE.match(f.name) for f in optim_dir.iterdir())
    return {m[1] for m in matches if m}


def sweep_targets(optim_dir):
    """Return [aspect, iota, m, n] as strings, from run_params.txt or the folder name and logs."""
    params_file = optim_dir / 'run_params.txt'
    params = params_from_file(params_file) if params_file.is_file() else params_from_name_and_logs(optim_dir)
    try:
        float(params[0]), float(params[1])
    except ValueError:
        raise ValueError(f'aspect/iota targets are not numbers: {params[0]!r}, {params[1]!r}')
    return params


def final_point(residuals_file):
    """Return (function_evaluation, F(0), F(1)) of the lowest-objective valid row, or None if there is none."""
    with open(residuals_file, newline='') as f:
        lines = list(csv.reader(f))
    header = [h.strip() for h in lines[4]]  # 4 lines of problem info, then the header (pandas skiprows=4)
    i_eval, i_obj = header.index('function_evaluation'), header.index('objective_function')
    i_f0, i_f1 = header.index('F(0)'), header.index('F(1)')

    best = None
    for row in lines[5:]:
        if not row:
            continue
        f0 = float(row[i_f0])
        if f0 >= 1e10:  # failed VMEC evaluation, same filter as the plot scripts
            continue
        obj = float(row[i_obj])
        if best is None or obj < best[0]:
            best = (obj, int(row[i_eval]), f0, float(row[i_f1]))
    return None if best is None else best[1:]


def classify(run_dir, aspect_target, iota_target, aspect_tol, iota_tol):
    """Return a dict with the verdict ('success'/'fail'), a reason and the numbers behind it."""
    result = {'verdict': 'fail', 'aspect': None, 'iota': None}
    if not (run_dir / 'wout_final.nc').is_file():
        return {**result, 'reason': 'no wout_final.nc (crashed or hit the time limit)'}
    residuals = sorted(run_dir.glob('residuals_*.dat'))
    if not residuals:
        return {**result, 'reason': 'no residuals_*.dat'}

    point = final_point(residuals[-1])
    if point is None:
        return {**result, 'reason': f'no valid evaluation in {residuals[-1].name}'}
    evaluation, f0, f1 = point

    # The residuals are unweighted, so value = F + target
    aspect, iota = f0 + aspect_target, f1 + iota_target
    aspect_err = abs(aspect - aspect_target) / abs(aspect_target)
    iota_err = abs(iota - iota_target) / abs(iota_target)

    problems = []
    if aspect_err > aspect_tol:
        problems.append(f'aspect {aspect_err:.1%} off')
    if iota_err > iota_tol:
        problems.append(f'iota {iota_err:.1%} off')
    return {
        'verdict': 'fail' if problems else 'success',
        'reason': '; '.join(problems) or 'within tolerance',
        'aspect': aspect, 'aspect_err': aspect_err, 'iota': iota, 'iota_err': iota_err,
        'source': f'{residuals[-1].name}, function_evaluation {evaluation} (lowest objective in the last stage)',
    }


def task_index(run_name):
    """batch_optim.slurm array task of a run: t<N>_noqs -> N-1, t<N>_qs -> N+4."""
    target, tag = run_name[1], run_name.split('_', 1)[1]
    return int(target) - 1 + (5 if tag == 'qs' else 0)


def write_sort_result(run_dir, result, targets, aspect_tol, iota_tol):
    aspect_target, iota_target = targets[0], targets[1]
    lines = [f"verdict: {result['verdict']}", f"reason: {result['reason']}"]
    if result['aspect'] is not None:
        lines += [
            f"aspect: {result['aspect']:.4f} (target {aspect_target}, rel err {result['aspect_err']:.1%}, "
            f"tolerance {aspect_tol:.0%})",
            f"iota: {result['iota']:.4f} (target {iota_target}, rel err {result['iota_err']:.1%}, "
            f"tolerance {iota_tol:.0%})",
            f"from: {result['source']}",
        ]
    lines.append(f"sorted: {datetime.now():%Y-%m-%d %H:%M}")
    (run_dir / 'sort_result.txt').write_text('\n'.join(lines) + '\n')


def move_sweep(optim_dir, targets, results, aspect_tol, iota_tol):
    """Move each run of one sweep folder to runs/<verdict>/<sweep>/ (runs already on the right side stay put), then
    clean up the folder if no runs are left in it."""
    sweep_files = [f for pattern in SWEEP_FILES for f in optim_dir.glob(pattern)]
    for run_name, result in results:
        if result['verdict'] == side_of(optim_dir):
            write_sort_result(optim_dir / run_name, result, targets, aspect_tol, iota_tol)
            continue

        dest_sweep = RUNS_DIR / result['verdict'] / optim_dir.name
        dest_sweep.mkdir(parents=True, exist_ok=True)

        for f in sweep_files:
            if not (dest_sweep / f.name).exists():
                shutil.copy2(f, dest_sweep / f.name)
        if not (dest_sweep / 'run_params.txt').exists():
            # vmec_input isn't recoverable for sweeps made before run_params.txt existed
            (dest_sweep / 'run_params.txt').write_text('vmec_input,aspect,iota,m,n\n,' + ','.join(targets) + '\n')

        log_re = re.compile(rf'^optim_\d+_{task_index(run_name)}\.(out|err)$')
        for log in optim_dir.iterdir():
            if log_re.match(log.name):
                shutil.move(str(log), str(dest_sweep / log.name))

        shutil.move(str(optim_dir / run_name), str(dest_sweep / run_name))
        write_sort_result(dest_sweep / run_name, result, targets, aspect_tol, iota_tol)

    if any(d.is_dir() for d in optim_dir.glob('t[1-5]_*qs')):
        return  # some runs stayed (re-sort), so the folder keeps its sweep-level files
    for f in sweep_files:
        f.unlink()
    leftovers = sorted(f.name for f in optim_dir.iterdir())
    if leftovers:
        print(f'  kept {label(optim_dir)}: not empty after sorting ({", ".join(leftovers)})')
    else:
        optim_dir.rmdir()


def fmt(value, err):
    return f'{value:8.3f} {err:6.1%}' if value is not None else f'{"-":>8} {"-":>6}'


def main():
    parser = argparse.ArgumentParser(description='Sort finished runs into runs/success/ and runs/fail/.')
    parser.add_argument('optim_dirs', nargs='*', help='optim-* folders to sort')
    parser.add_argument('--all', action='store_true', help='sort every unsorted optim-* folder in runs/')
    parser.add_argument('--resort', action='store_true',
                        help='also re-judge already-sorted runs in runs/success/ and runs/fail/ (e.g. new tolerances)')
    parser.add_argument('--dry-run', action='store_true', help='print the verdicts without moving anything')
    parser.add_argument('--aspect-tol', type=float, default=ASPECT_TOL,
                        help=f'allowed relative error in aspect ratio (default {ASPECT_TOL})')
    parser.add_argument('--iota-tol', type=float, default=IOTA_TOL,
                        help=f'allowed relative error in mean iota (default {IOTA_TOL})')
    args = parser.parse_args()

    if args.all == bool(args.optim_dirs):
        parser.error('give either optim-* folders or --all')
    if args.all:
        patterns = ['optim-*'] + ([f'{v}/optim-*' for v in VERDICTS] if args.resort else [])
        optim_dirs = sorted(d for p in patterns for d in RUNS_DIR.glob(p) if d.is_dir())
        if not optim_dirs:
            sys.exit(f'no {"" if args.resort else "unsorted "}optim-* folders in {RUNS_DIR}')
    else:
        optim_dirs = [Path(d).resolve() for d in args.optim_dirs]

    running = running_job_ids()
    if running is None:
        print('warning: squeue not available; can\'t check for sweeps that are still running', file=sys.stderr)

    sweeps, skipped, errors = [], [], []
    for optim_dir in optim_dirs:
        if not optim_dir.is_dir():
            errors.append(f'{optim_dir.name}: not a directory')
            continue
        if side_of(optim_dir) != 'unsorted' and not args.resort:
            errors.append(f'{label(optim_dir)}: already sorted; use --resort to judge it again')
            continue
        active = sweep_job_ids(optim_dir) & (running or set())
        if active:
            skipped.append(f'{optim_dir.name}: job(s) {", ".join(sorted(active))} still in squeue')
            continue
        try:
            targets = sweep_targets(optim_dir)
        except ValueError as e:
            errors.append(f'{optim_dir.name}: {e}')
            continue
        run_dirs = sorted(d for d in optim_dir.glob('t[1-5]_*qs') if d.is_dir())
        if not run_dirs:
            errors.append(f'{optim_dir.name}: no t<N>_qs/ or t<N>_noqs/ runs')
            continue

        aspect_target, iota_target = float(targets[0]), float(targets[1])
        results = [(d.name, classify(d, aspect_target, iota_target, args.aspect_tol, args.iota_tol))
                   for d in run_dirs]
        # A run already on its verdict's side doesn't move, so only a different existing run is a clash
        conflicts = [f"{r['verdict']}/{optim_dir.name}/{name}" for name, r in results
                     if r['verdict'] != side_of(optim_dir)
                     and (RUNS_DIR / r['verdict'] / optim_dir.name / name).exists()]
        if conflicts:
            skipped.append(f'{optim_dir.name}: already exists: {", ".join(conflicts)}')
            continue
        sweeps.append((optim_dir, targets, results))

    if errors:
        print(f'{len(errors)} folder(s) can\'t be sorted; nothing moved:', file=sys.stderr)
        for error in errors:
            print('  ' + error, file=sys.stderr)
        sys.exit(1)

    print(f'tolerances: aspect {args.aspect_tol:.0%}, iota {args.iota_tol:.0%}')
    print(f'  {"run":<8} {"aspect":>8} {"err":>6} {"iota":>8} {"err":>6}  {"was -> now":<20}  reason')
    moved = {'success': 0, 'fail': 0}
    stayed = 0
    for optim_dir, targets, results in sweeps:
        print(f'{label(optim_dir)}  (aspect target {targets[0]}, iota target {targets[1]})')
        side = side_of(optim_dir)
        for name, r in results:
            if r['verdict'] == side:
                stayed += 1
            else:
                moved[r['verdict']] += 1
            change = f"{side} -> {r['verdict']}"
            print(f"  {name:<8} {fmt(r['aspect'], r.get('aspect_err'))} {fmt(r['iota'], r.get('iota_err'))}"
                  f"  {change:<20}  {r['reason']}")
        if not args.dry_run:
            move_sweep(optim_dir, targets, results, args.aspect_tol, args.iota_tol)

    for s in skipped:
        print(f'skipped {s}')
    action = 'would move' if args.dry_run else 'moved'
    summary = f'{action} {moved["success"]} run(s) to success/, {moved["fail"]} to fail/'
    if args.resort:
        summary += f'; {stayed} already on the right side'
    print(f'{summary}; {len(skipped)} folder(s) skipped')


if __name__ == '__main__':
    main()
