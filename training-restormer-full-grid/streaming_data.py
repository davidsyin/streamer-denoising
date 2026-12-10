"""On-demand Afivo samples and resumable, one-sample-at-a-time NPY export."""
import fcntl
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from data_physics import add_noise

FIELDS = ('charge_density', 'electron_velocity_r', 'electron_velocity_z')


def read_npy_header(stream):
    """Read the scalar-array formats we write using NumPy's public API."""
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): np.lib.format.read_array_header_1_0,
               (2, 0): np.lib.format.read_array_header_2_0}
    if version not in readers:
        raise ValueError(f'Unsupported NPY version: {version}; expected 1.0 or 2.0')
    return readers[version](stream)


def identity(path):
    stat = Path(path).stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino)


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def discover_samples(uniform, start=300, stop=500, cycles=(1,), shape=(10240, 1536)):
    """Keep the notebook's directory slice; retain only metadata in memory."""
    uniform = Path(uniform).resolve()
    rows = []
    for run in os.listdir(uniform)[start:stop]:
        for cycle in cycles:
            path = uniform / run / f'streamer_{cycle:06d}.h5'
            if not path.exists():
                print(f'{path}: missing, skipped', flush=True)
                continue
            with h5py.File(path, 'r') as f:
                if not f.attrs.get('uniform_export_complete', False):
                    raise ValueError(f'Incomplete source: {path}')
                if not all(k in f and f[k].shape == tuple(shape) for k in FIELDS):
                    raise ValueError(f'Incorrect fields/shape: {path}')
                validation = json.loads(f.attrs['uniform_validation_json'])
                low, high = validation['ranges']['charge_density']
                if low == high:
                    continue
                meta = json.loads(f.attrs['run_metadata_json'])
            rows.append(dict(path=str(path), run=run, cycle=cycle,
                split={'validation': 'val'}.get(meta['split'], meta['split']),
                shape=list(shape), source_identity=identity(path)))
    if not rows:
        raise ValueError('No usable source samples')
    return rows


def load_fields(row):
    if identity(row['path']) != row['source_identity']:
        raise RuntimeError(f"Source changed: {row['path']}")
    with h5py.File(row['path'], 'r') as f:
        dtype = np.result_type(*(f[k].dtype for k in FIELDS), np.float32)
        fields = np.empty((*row['shape'], 3), dtype=dtype)
        for channel, key in enumerate(FIELDS):
            fields[..., channel] = f[key][:]
    if not np.isfinite(fields).all():
        raise ValueError(f"Nonfinite source: {row['path']}")
    return fields


def noise_charge(fields, index, seed, p):
    # Only allocate charge-sized noise arrays; velocities stay unchanged.
    fields[..., 0] = add_noise(fields[..., 0], p=p,
        rng=np.random.default_rng(np.random.SeedSequence([seed, index])))
    return fields


class SnapshotSequence:
    """List-like access without caching sample arrays or allocating a full dataset."""
    def __init__(self, samples, noisy=False, seed=20261129, p=10):
        self.samples, self.noisy, self.seed, self.p = samples, noisy, seed, p

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if not isinstance(index, (int, np.integer)):
            raise TypeError('Load one sample by integer index')
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        fields = load_fields(self.samples[index])
        return noise_charge(fields, index, self.seed, self.p) if self.noisy else fields


def export_corrections(samples, predict, output_dir, checkpoint, seed=20261129, p=10):
    """Append one prediction/correction pair, fsync, then commit progress.

    Partial files have their final NPY headers but grow by one sample at a time.
    They are renamed to the watched filenames only after every sample is saved.
    RAM and resident mapped pages do not grow with the number of samples.
    """
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path(checkpoint).resolve()
    with (output_dir / 'correction-export.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not samples:
            raise ValueError('No samples to export')
        shape = (len(samples), *samples[0]['shape'])
        if any(tuple(r['shape']) != shape[1:] for r in samples):
            raise ValueError('Source shapes differ')
        manifest = dict(version=1, samples=samples, shape=list(shape), seed=seed, noise_p=p,
            checkpoint=str(checkpoint), checkpoint_identity=identity(checkpoint),
            target='clean charge - Restormer prediction; velocities unchanged')
        manifest_path = output_dir / 'correction-sources.json'
        progress_path = output_dir / 'correction-export-progress.json'
        finals = [output_dir / f'correction_{kind}.npy' for kind in ('inputs', 'labels')]
        partials = [path.with_suffix('.partial.npy') for path in finals]
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('Export sources/checkpoint/settings changed; use a new output directory')
        else:
            if any(path.exists() for path in finals + partials):
                raise FileExistsError('Existing arrays without export metadata; refusing to overwrite')
            atomic_json(manifest_path, manifest)
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else dict(completed=0)
        completed = progress['completed']
        if not 0 <= completed <= len(samples):
            raise ValueError('Invalid export progress')
        dtypes = (np.dtype('float32'), np.dtype('float64'))
        files = []
        try:
            for final, partial, dtype in zip(finals, partials, dtypes):
                path = final if final.exists() else partial
                if final.exists() and completed != len(samples):
                    raise RuntimeError('Final file exists before all samples were committed')
                if not path.exists():
                    if completed:
                        raise FileNotFoundError(path)
                    with path.open('xb') as stream:
                        np.lib.format.write_array_header_2_0(stream, dict(
                            descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape))
                stream = path.open('r+b')
                files.append(stream)
                found_shape, fortran, found_dtype = read_npy_header(stream)
                if found_shape != shape or fortran or found_dtype != dtype:
                    raise ValueError(f'Incompatible partial array: {path}')
                offset = stream.tell()
                committed_size = offset + completed * int(np.prod(shape[1:])) * dtype.itemsize
                if path.stat().st_size < committed_size:
                    raise EOFError(f'Committed data is truncated: {path}')
                if final.exists():
                    if path.stat().st_size != committed_size:
                        raise ValueError(f'Final array size changed: {path}')
                else:
                    # Drop only an uncommitted tail left by an interrupted sample.
                    stream.truncate(committed_size)
                stream.seek(committed_size)
            for index in range(completed, len(samples)):
                fields = load_fields(samples[index])
                label = fields[..., 0].copy()
                noise_charge(fields, index, seed, p)
                prediction = np.asarray(predict(fields), dtype=np.float32)
                del fields
                if prediction.shape != shape[1:] or not np.isfinite(prediction).all():
                    raise ValueError(f'Invalid prediction for sample {index}')
                correction = np.subtract(label, prediction, dtype=np.float64)
                del label
                for stream, array in zip(files, (prediction, correction)):
                    np.ascontiguousarray(array).tofile(stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                del prediction, correction, array
                progress.update(completed=index + 1, total=len(samples), state='writing',
                    updated_unix=time.time())
                atomic_json(progress_path, progress)
                print(f"Saved correction {index + 1}/{len(samples)} ({samples[index]['run']})", flush=True)
        finally:
            for stream in files:
                stream.close()
        for partial, final in zip(partials, finals):
            if partial.exists():
                partial.replace(final)
        progress.update(state='complete', total=len(samples), updated_unix=time.time())
        atomic_json(progress_path, progress)
        return tuple(np.load(path, mmap_mode='r', allow_pickle=False) for path in finals)
