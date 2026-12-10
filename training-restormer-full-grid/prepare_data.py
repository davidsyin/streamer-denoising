"""Recover the completed prefix of Untitled.ipynb without keeping it in RAM."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import json
import re
import time
from pathlib import Path
import h5py
import numpy as np
from data_physics import DATA_VERSION, add_noise, numpy_cell_currents

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'training-data-1000'
FIELDS = ['charge_density', 'electron_velocity_r', 'electron_velocity_z']
SHAPE = (10240, 1536, 3)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def make_manifest():
    notebook = json.loads((SOURCE / 'Untitled.ipynb').read_text())
    cell = next(c for c in notebook['cells'] if 'for run in os.listdir("uniform")' in ''.join(c.get('source', [])))
    output = ''.join(''.join(o.get('text', [])) for o in cell.get('outputs', []))
    events = re.findall(r'(run_\d+) (done|errored)', output)
    if not events:
        raise RuntimeError('Cannot identify the completed notebook prefix')
    last_run = events[-1][0]
    last_cycle = sum(run == last_run for run, _ in events)
    order = os.listdir(SOURCE / 'uniform')
    rows = []
    for run in order[:order.index(last_run) + 1]:
        for cycle in range(1, (last_cycle if run == last_run else 4) + 1):
            path = SOURCE / 'uniform' / run / f'streamer_{cycle:06d}.h5'
            if not path.exists():
                continue
            with h5py.File(path, 'r') as f:
                if not all(k in f and f[k].shape == SHAPE[:2] for k in FIELDS):
                    raise ValueError(f'Incorrect fields/shape in {path}')
                if not f.attrs.get('uniform_export_complete', False):
                    raise ValueError(f'Incomplete source: {path}')
                ranges = json.loads(f.attrs['uniform_validation_json'])['ranges']['charge_density']
                if ranges[0] == ranges[1]:
                    continue
                metadata = json.loads(f.attrs['run_metadata_json'])
                split = {'validation': 'val'}.get(metadata['split'], metadata['split'])
                rows.append(dict(path=str(path), run=run, cycle=cycle, split=split,
                                 seed=20261122 + len(rows), time_s=float(f.attrs['time_s']),
                                 source_size=path.stat().st_size, source_mtime_ns=path.stat().st_mtime_ns))
    expected = sum(status == 'done' for _, status in events)
    if len(rows) != expected:
        raise ValueError(f'Recovered {len(rows)} snapshots; notebook logged {expected}. Inspect before proceeding.')
    manifest = dict(samples=rows, shape=[len(rows), *SHAPE], channels=FIELDS,
                    label='clean rho with unchanged velocity auxiliaries (not correction)',
                    data_version=DATA_VERSION,
                    noise='multiplicative N(0,1)/sqrt(10) on charge only; velocity channels unchanged',
                    prefix_last_run=last_run, prefix_last_cycle=last_cycle,
                    split_policy='Original simulation run metadata; all snapshots of a run stay together',
                    input=str(SOURCE / 'data_all_full_current.npy'),
                    label_path=str(SOURCE / 'data_all_full_current_label.npy'))
    atomic_json(HERE / 'manifest.json', manifest)
    return manifest


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--regenerate',action='store_true',help='Explicitly regenerate existing arrays using the current noise definition')
    args=parser.parse_args()
    manifest = json.loads((HERE / 'manifest.json').read_text()) if (HERE / 'manifest.json').exists() else make_manifest()
    shape = tuple(manifest['shape'])
    progress_path = HERE / 'generation-progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else dict(completed=0, statistics=[],data_version=DATA_VERSION)
    if args.regenerate:
        manifest.update(data_version=DATA_VERSION, noise='multiplicative N(0,1)/sqrt(10) on charge only; velocity channels unchanged',
                        label='clean rho with unchanged velocity auxiliaries (not correction)')
        atomic_json(HERE/'manifest.json',manifest)
        progress=dict(completed=0,statistics=[],data_version=DATA_VERSION,state='generating')
        atomic_json(progress_path,progress)
    if manifest.get('data_version')!=DATA_VERSION or progress.get('data_version')!=DATA_VERSION:
        raise RuntimeError('Old noise definition detected; use --regenerate explicitly')
    arrays = []
    for key in ('input', 'label_path'):
        path = Path(manifest[key])
        if path.exists():
            array = np.load(path, mmap_mode='r+')
            if array.shape != shape or array.dtype != np.float32:
                raise ValueError(f'Refusing to overwrite incompatible data: {path}')
        else:
            if progress['completed']:
                raise RuntimeError('Progress exists but an output file is missing')
            array = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=shape)
        arrays.append(array)
    noisy_out, clean_out = arrays
    for index in range(progress['completed'], len(manifest['samples'])):
        row = manifest['samples'][index]
        p = Path(row['path'])
        if p.stat().st_size != row['source_size'] or p.stat().st_mtime_ns != row['source_mtime_ns']:
            raise RuntimeError(f'Source changed: {p}')
        rng = np.random.default_rng(row['seed'])
        stats = dict(count=0, clean_sum=np.zeros(3), clean_square=np.zeros(3),
                     noise_square=np.zeros(3), current_noise_square=np.zeros(2),cell_current_noise_square=0.)
        with h5py.File(p, 'r') as f:
            for start in range(0, SHAPE[0], 256):
                end = min(start + 256, SHAPE[0])
                clean = np.stack([f[k][start:end] for k in FIELDS], axis=-1).astype(np.float32)
                noisy = add_noise(clean,rng=rng)
                if not np.array_equal(noisy[...,1:],clean[...,1:]):
                    raise AssertionError('Velocity must remain exactly unchanged')
                if not np.isfinite(clean).all() or not np.isfinite(noisy).all():
                    raise ValueError(f'Nonfinite data: {p}')
                clean_out[index, start:end] = clean
                noisy_out[index, start:end] = noisy
                c, n = clean.astype(np.float64), noisy.astype(np.float64)
                stats['count'] += c.shape[0] * c.shape[1]
                stats['clean_sum'] += c.sum(axis=(0, 1))
                stats['clean_square'] += (c*c).sum(axis=(0, 1))
                stats['noise_square'] += ((n-c)**2).sum(axis=(0, 1))
                stats['current_noise_square'] += ((n[..., :1]*n[..., 1:] - c[..., :1]*c[..., 1:])**2).sum(axis=(0, 1))
        # Publish a sample only after both arrays are flushed. An interrupted row is regenerated.
        noisy_out.flush(); clean_out.flush()
        # Include adjacent z cells for exact shared-face values at slab boundaries.
        for start in range(0,SHAPE[0],256):
            end=min(start+256,SHAPE[0]);lo=max(0,start-1);hi=min(SHAPE[0],end+1)
            c=np.array(clean_out[index,lo:hi],dtype=np.float64)
            n=np.array(noisy_out[index,lo:hi],dtype=np.float64)
            target=numpy_cell_currents(c[...,0],c[...,1:],.015,.1/SHAPE[0])
            actual=numpy_cell_currents(n[...,0],n[...,1:],.015,.1/SHAPE[0])
            sl=slice(start-lo,end-lo)
            stats['cell_current_noise_square']+=sum(np.square(a[sl]-b[sl]).sum() for a,b in zip(actual[:2],target[:2]))
        progress['statistics'].append({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in stats.items()})
        progress.update(completed=index+1, total=len(manifest['samples']), updated_unix=time.time(), state='generating')
        atomic_json(progress_path, progress)
        print(json.dumps(dict(completed=index+1, total=len(manifest['samples']), run=row['run'], cycle=row['cycle'])), flush=True)
    train = [s for r,s in zip(manifest['samples'],progress['statistics']) if r['split']=='train']
    count = sum(s['count'] for s in train)
    mean = np.sum([s['clean_sum'] for s in train],axis=0)/count
    std = np.sqrt(np.maximum(np.sum([s['clean_square'] for s in train],axis=0)/count-mean**2,1e-30))
    noise_rms = np.sqrt(np.sum([s['noise_square'] for s in train],axis=0)/count)
    current_noise_rms = np.sqrt(np.sum([s['current_noise_square'] for s in train],axis=0)/count)
    cell_current_noise_rms=float(np.sqrt(sum(s['cell_current_noise_square'] for s in train)/(2*count)))
    normalization = dict(mean=mean.tolist(), std=std.tolist(), noise_rms=noise_rms.tolist(),
                         current_noise_rms=current_noise_rms.tolist(), source='training split only, all pixels',
                         cell_current_noise_rms_A=cell_current_noise_rms,
                         data_version=DATA_VERSION,channels=FIELDS)
    atomic_json(HERE/'normalization.json',normalization)
    split = {phase:[i for i,r in enumerate(manifest['samples']) if r['split']==phase] for phase in ('train','val','test')}
    if not all(split.values()): raise ValueError('Empty split')
    atomic_json(HERE/'split-indices.json',split)
    progress.update(state='complete',updated_unix=time.time());atomic_json(progress_path,progress)
    print(json.dumps(dict(state='complete',split_counts={k:len(v) for k,v in split.items()},normalization=normalization)),flush=True)


if __name__ == '__main__':
    main()
