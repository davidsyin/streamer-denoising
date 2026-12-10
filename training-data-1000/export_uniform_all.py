"""Resumable, validated uniform export of existing and newly generated snapshots."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import json
import multiprocessing
from pathlib import Path
import re
import shutil
import time
import traceback

import h5py
import numpy as np
from dataset import ROOT, uniform, sha256, write_json

FIELDS = ['charge_density', 'electron_velocity_r', 'electron_velocity_z']
SHAPE = (10240, 1536)
NAME = re.compile(r'streamer_[0-9]{6}\.h5$')


def fingerprint(path):
    stat = path.stat()
    return f'{stat.st_size}:{stat.st_mtime_ns}'


def export_one(source_string, target_string):
    source, target = Path(source_string), Path(target_string)
    started = time.monotonic()
    identity = fingerprint(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with h5py.File(target) as f:
            if (f.attrs.get('uniform_export_complete', False)
                    and f.attrs.get('native_file_fingerprint') == identity
                    and all(k in f and f[k].shape == SHAPE for k in FIELDS)):
                return dict(state='complete', bytes=target.stat().st_size,
                            fingerprint=identity, reused=True)
        raise RuntimeError(f'Existing output does not match validated source: {target}')
    temporary = target.with_suffix('.partial.h5')
    # A prior interrupted attempt may leave this file; uniform opens it with w.
    uniform(source, temporary, FIELDS)
    with h5py.File(source) as native, h5py.File(temporary, 'r+') as out:
        assert fingerprint(source) == identity, 'Source changed during export'
        reference_charge = json.loads(native.attrs['validation_json'])['net_charge_C']
        r, z = out['r'][:], out['z'][:]
        dx = .1/10240
        np.testing.assert_allclose(r, (np.arange(1536)+.5)*dx, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(z, (np.arange(10240)+.5)*dx, rtol=1e-12, atol=1e-15)
        volume = 2*np.pi*r*dx*dx
        charge = 0.
        abs_charge = 0.
        ranges = {}
        for name in FIELDS:
            ds = out[name]
            assert ds.shape == SHAPE and ds.dtype == np.dtype('float64')
            minimum, maximum = np.inf, -np.inf
            for start in range(0, SHAPE[0], 256):
                a = ds[start:start+256, :]
                assert np.isfinite(a).all(), f'Nonfinite values in {name}'
                minimum = min(minimum, float(a.min()))
                maximum = max(maximum, float(a.max()))
                if name == 'charge_density':
                    charge += float(np.sum(a*volume))
                    abs_charge += float(np.sum(abs(a)*volume))
            ranges[name] = [minimum, maximum]
        tolerance = max(1e-18, abs(reference_charge)*1e-9, abs_charge*1e-12)
        assert abs(charge-reference_charge) <= tolerance, 'Remap changed total charge'
        out.attrs.update(native_file=str(source.resolve()), native_file_fingerprint=identity,
                         native_file_sha256=sha256(source), uniform_export_complete=True,
                         uniform_export_fields=json.dumps(FIELDS),
                         uniform_validation_json=json.dumps(dict(net_charge_C=charge,
                             native_net_charge_C=reference_charge, tolerance_C=tolerance,
                             ranges=ranges)))
    temporary.replace(target)
    return dict(state='complete', bytes=target.stat().st_size,
                fingerprint=identity, elapsed_s=time.monotonic()-started,
                time_s=float(out_time(source)), net_charge_C=charge)


def out_time(source):
    with h5py.File(source) as f:
        return f.attrs['time_s']


def simulation_counts():
    counts, failures = {}, {}
    for folder in (ROOT/'runs').glob('run_*'):
        p = folder/'status.json'
        state = json.loads(p.read_text()) if p.exists() else dict(state='pending')
        name = state['state']
        counts[name] = counts.get(name, 0)+1
        if name == 'failed':
            failures[folder.name] = state.get('error', 'unknown')
    return counts, failures


def main(args):
    destination = ROOT/'uniform'
    destination.mkdir(exist_ok=True)
    with (destination/'export.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        index_path = destination/'index.json'
        records = json.loads(index_path.read_text()) if index_path.exists() else {}
        futures, active_paths = {}, set()
        sources = []
        last_scan, last_report = -np.inf, -np.inf
        started = time.time()
        def report(state):
            counts, failures = simulation_counts()
            available = {str(p.relative_to(ROOT/'runs')) for p in sources}
            done = sum(r.get('state') == 'complete' for k, r in records.items() if k in available)
            failed = {k: r for k, r in records.items() if k in available and r.get('state') == 'failed'}
            write_json(destination/'status.json', dict(state=state, pid=os.getpid(),
                started_unix=started, updated_unix=time.time(), workers=args.workers,
                watch=args.watch, fields=FIELDS, shape_z_r=list(SHAPE), dtype='float64',
                native_snapshots_available=len(sources), complete=done,
                exporting=len(futures), failed=len(failed),
                queued=max(0, len(sources)-done-len(failed)-len(futures)),
                uniform_bytes=sum(r.get('bytes', 0) for k,r in records.items() if k in available),
                free_bytes=shutil.disk_usage(ROOT).free,
                simulations=counts, failed_simulations=failures))
            write_json(index_path, records)
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context('spawn')) as pool:
            while True:
                now = time.monotonic()
                if now-last_scan >= 30:
                    sources = sorted(p for p in (ROOT/'runs').glob('run_*/data/*.h5') if NAME.fullmatch(p.name))
                    last_scan = now
                stopped = (destination/'STOP').exists()
                low_disk = shutil.disk_usage(ROOT).free < args.reserve_gib*1024**3
                if not stopped and not low_disk:
                    for source in sources:
                        if len(futures) >= args.workers:
                            break
                        key = str(source.relative_to(ROOT/'runs'))
                        if key in active_paths:
                            continue
                        previous = records.get(key, {})
                        if previous.get('fingerprint') == fingerprint(source):
                            if previous.get('state') == 'failed':
                                continue
                            if previous.get('state') == 'complete' and (destination/previous['file']).exists():
                                continue
                        target = destination/source.parent.parent.name/source.name
                        future = pool.submit(export_one, str(source), str(target))
                        futures[future] = (key, source, target)
                        active_paths.add(key)
                if now-last_report >= 10:
                    report('stopping' if stopped else 'waiting_for_disk' if low_disk else 'running')
                    last_report = now
                if futures:
                    done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        key, source, target = futures.pop(future)
                        active_paths.remove(key)
                        try:
                            records[key] = future.result()
                            records[key]['file'] = str(target.relative_to(destination))
                        except Exception as exc:
                            records[key] = dict(state='failed', fingerprint=fingerprint(source),
                                                error=str(exc), traceback=traceback.format_exc())
                            print(f'FAILED {key}: {exc}', flush=True)
                    continue
                if stopped:
                    report('stopped')
                    break
                counts, _ = simulation_counts()
                producing = any(counts.get(k, 0) for k in ['pending', 'running', 'exporting'])
                if not low_disk and (not args.watch or not producing):
                    # Rescan once to include a producer's last atomic rename.
                    latest = sorted(p for p in (ROOT/'runs').glob('run_*/data/*.h5') if NAME.fullmatch(p.name))
                    if latest != sources:
                        sources, last_scan = latest, now
                        continue
                    report('finished_with_export_errors' if any(r.get('state')=='failed' for r in records.values())
                           else 'finished_available_snapshots')
                    break
                report('waiting_for_disk' if low_disk else 'watching_for_new_snapshots')
                time.sleep(30)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--reserve-gib', type=float, default=100)
    args = p.parse_args()
    if args.workers < 1:
        p.error('workers must be positive')
    main(args)
