"""Prepare, run and export independent streamer-fluid training trajectories.

Native AMR snapshots retain SI fields and cell geometry in compressed HDF5.
The uniform exporter uses conservative piecewise-constant prolongation; it
does not interpolate through the undefined ghosts of derived Silo fields.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.cache/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME', str(Path(__file__).resolve().parent/'.cache'))

import h5py
import numpy as np
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parent
SOLVER = ROOT / 'solver'
EXE = SOLVER / 'programs/standard_2d/streamer'
sys.path.insert(0, str(SOLVER / 'afivo/tools'))
from raw_reader import load_file, get_grid_properties, get_domain_properties
from plot_raw_data import get_uniform_data

FIELDS = {
    'rho': ('charge_density', 'C m^-3'),
    'e': ('electron_density', 'm^-3'),
    'N2_plus': ('N2_plus_density', 'm^-3'),
    'O2_plus': ('O2_plus_density', 'm^-3'),
    'O_min': ('O_minus_density', 'm^-3'),
    'O2_min': ('O2_minus_density', 'm^-3'),
    'ue_r': ('electron_velocity_r', 'm s^-1'),
    'ue_z': ('electron_velocity_z', 'm s^-1'),
    'E_r': ('electric_field_r', 'V m^-1'),
    'E_z': ('electric_field_z', 'V m^-1'),
    'mu_e': ('electron_mobility', 'm^2 V^-1 s^-1'),
    'D_e': ('electron_diffusion', 'm^2 s^-1'),
}


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(field, density, end_ns=100, output_ns=2, seed_density=2.2e20):
    """Physical settings follow paper section 2.2; numerical differences explicit."""
    return f'''# Independent Afivo approximation to the paper's fluid data.
# Field sign: positive -> positive streamer; negative -> negative streamer.
cylindrical = T
domain_len = 0.015 0.1
coarse_grid_size = 24 160
box_size = 8
periodic = F F
end_time = {end_ns * 1e-9:.16g}
use_end_streamer_length = T
end_streamer_length = 0.06
initial_streamer_pos_steps_wait = 5
memory_limit_GB = 12
gas%pressure = 1.01325
gas%temperature = 300
gas%components = N2 O2
gas%fractions = 0.79 0.21
field_given_by = 'field {field * 1e5:.16g}'
# Radial potential BC uses the Afivo default (homogeneous).
background_density = {density:.16g}
seed_density = {seed_density:.16g}
seed_charge_type = 0
seed_rel_r0 = 0.0 0.0
seed_rel_r1 = 0.0 0.2
seed_width = 1e-3
seed_falloff = gaussian
input_data%file = {SOLVER / 'transport_data/air_light_example_v0.txt'}
input_data%old_style = F
photoi%enabled = T
# Use Afivo defaults for photoionization fit, efficiency/update cadence,
# time stepping, and all AMR criteria; no paper-specific overrides.
output%name = output/streamer
output%dt = {output_ns * 1e-9:.16g}
output%only = rhs e N2_plus O2_plus O_min O2_min
output%training_fields = T
silo_write = T
datfile%write = F
plane%write = F
'''


def prepare():
    manifest = ROOT / 'manifest.json'
    if manifest.exists():
        raise RuntimeError('Manifest already exists; refusing to overwrite run settings')
    rows = []
    for polarity in [-1, 1]:
        for density in np.logspace(10, 14, 5):
            for field in np.linspace(10, 30, 9):
                rows.append(dict(polarity=polarity, field_kV_cm=polarity*field,
                                 background_density_m3=float(density), design='paper_grid'))
    for polarity in [-1, 1]:
        design = qmc.LatinHypercube(d=2, seed=20261105 + polarity).random(455)
        for field, logn in design:
            rows.append(dict(polarity=polarity, field_kV_cm=polarity*(10+20*field),
                             background_density_m3=10**(10+4*logn), design='range_extension'))
    # Split by whole trajectory, never by nearby frames from the same simulation.
    rng = np.random.default_rng(20261105)
    splits = np.array(['train']*700 + ['validation']*200 + ['test']*100)
    rng.shuffle(splits)
    for i, row in enumerate(rows):
        row.update(id=f'run_{i:04d}', split=str(splits[i]))
        folder = ROOT / 'runs' / row['id']
        (folder / 'output').mkdir(parents=True)
        cfg = folder / 'streamer.cfg'
        cfg.write_text(config(row['field_kV_cm'], row['background_density_m3']))
        row.update(config_sha256=sha256(cfg), end_time_s=100e-9, output_dt_s=2e-9)
    assert len(rows) == 1000
    assert len({(r['field_kV_cm'], r['background_density_m3']) for r in rows}) == 1000
    write_json(manifest, dict(schema_version=1, seed=20261105,
        solver='Afivo-streamer defaults with diagnostic-only velocity output extension',
        numerical_settings='Afivo defaults for radial BC, photoionization, AMR and time stepping',
        upstream_commit='3b693779ac56753f5c900806ea21111d8a99ee89',
        exact_paper_replication=False, temperature_K=300, pressure_Pa=101325,
        domain_r_z_m=[0.015, 0.1], paper_uniform_shape_z_r=[10240, 1536],
        velocity_definition='u_e = -mu_e E - D_e grad(n_e)/n_e; current-state centered derivative',
        ion_velocity='zero (immobile ions)', neutral_gas_velocity='not evolved',
        departures=['Afivo solver and AMR instead of PETCLAW uniform FVM',
            'Zero radial normal derivative instead of free radial potential boundary',
            'Bourdon-3 photoionization instead of Celestin three-exponential fit',
            'Included Phelps/BOLSIG+ table; authors exact transport table unavailable',
            '910 additional parameter pairs within paper ranges',
            'Chosen output cadence 2 ns, time cap 100 ns, propagation stop 6 cm'],
        executable_sha256=sha256(EXE), transport_sha256=sha256(SOLVER/'transport_data/air_light_example_v0.txt'),
        runs=rows))
    print('Prepared 1000 distinct runs (90 paper parameter pairs + 910 within-range pairs).')


def extract(snapshot, destination, metadata=None):
    destination = Path(destination)
    tmp = destination.with_suffix('.tmp.h5')
    geometry = None
    summary = {}
    arrays = {}
    with h5py.File(tmp, 'w') as out:
        out.attrs.update(schema_version=1, geometry='axisymmetric_r_z',
            array_order='flat blocks; each block C-order r,z', snapshot=str(snapshot),
            source_sha256=sha256(snapshot),
            velocity_definition='-mu_e E - D_e grad(n_e)/n_e (centered current-state reconstruction)',
            ghost_cells_stored=False, ion_velocity_m_s=0.0)
        if metadata:
            out.attrs['run_metadata_json'] = json.dumps(metadata)
        for source, (name, unit) in FIELDS.items():
            grids, domain = load_file(str(snapshot), variable=source,
                                      silo_to_raw=str(SOLVER/'afivo/tools/silo_to_raw'))
            origins = np.array([g['r_min'] for g in grids])
            spacing = np.array([g['dr'] for g in grids])
            blocks = [g['values'][tuple(slice(a, b) for a, b in zip(g['ilo'], g['ihi']))]
                      for g in grids]
            shapes = np.array([a.shape for a in blocks])
            offsets = np.r_[0, np.cumsum(np.prod(shapes, axis=1))]
            vals = np.concatenate([a.ravel() for a in blocks])
            if geometry is None:
                geometry = (origins, spacing)
                out.create_dataset('block_origin_r_z', data=origins)
                out.create_dataset('block_spacing_r_z', data=spacing)
                out.create_dataset('block_shapes_r_z', data=shapes)
                out.create_dataset('block_offsets', data=offsets)
                out.attrs.update(time_s=domain['time'], cycle=domain['cycle'],
                    domain_r_min=domain['r_min'], domain_r_max=domain['r_max'])
                summary.update(time_s=float(domain['time']), blocks=len(grids),
                               cells=int(vals.size), min_dx_m=float(spacing.min()))
            else:
                np.testing.assert_array_equal(origins, geometry[0])
                np.testing.assert_array_equal(spacing, geometry[1])
                np.testing.assert_array_equal(shapes, out['block_shapes_r_z'][:])
            assert np.isfinite(vals).all(), f'Nonfinite {source}'
            ds = out.create_dataset(name, data=vals, compression='gzip',
                                    compression_opts=1, shuffle=True)
            ds.attrs['units'] = unit
            # Keep float64; near-neutral density cancellation is sensitive to rounding.
            arrays[name] = vals
        volume = np.concatenate([np.broadcast_to(
            (2*np.pi*(origin[0]+(np.arange(shape[0])+.5)*dr[0])*dr[0]*dr[1])[:, None], shape).ravel()
            for origin, dr, shape in zip(origins, spacing, shapes)])
        total_volume = float(volume.sum())
        np.testing.assert_allclose(total_volume, np.pi*.015**2*.1, rtol=1e-10)
        rho_species = 1.602176634e-19*(arrays['N2_plus_density']+arrays['O2_plus_density']
            - arrays['O_minus_density']-arrays['O2_minus_density']-arrays['electron_density'])
        charge_scale = max(1., float(np.max(abs(arrays['charge_density']))))
        np.testing.assert_allclose(arrays['charge_density'], rho_species,
                                   atol=2e-13*charge_scale, rtol=1e-10)
        summary.update(electron_number=float(np.sum(arrays['electron_density']*volume)),
                       net_charge_C=float(np.sum(arrays['charge_density']*volume)),
                       volume_m3=total_volume, bytes=0)
        out.attrs['validation_json'] = json.dumps(summary)
    tmp.replace(destination)
    summary['bytes'] = destination.stat().st_size
    return summary


def export_run(folder, metadata):
    folder = Path(folder)
    output = folder / 'data'
    output.mkdir(exist_ok=True)
    stems = sorted({p.stem for p in (folder/'output').glob('streamer_*.silo')} |
                   {p.stem for p in output.glob('streamer_*.h5')})
    if not stems:
        raise RuntimeError('No simulation snapshots')
    summaries = []
    for stem in stems:
        snapshot = folder/'output'/(stem+'.silo')
        target = output / (stem + '.h5')
        if target.exists():
            with h5py.File(target) as f:
                if snapshot.exists():
                    assert f.attrs['source_sha256'] == sha256(snapshot)
                s = json.loads(f.attrs['validation_json'])
                s['bytes'] = target.stat().st_size
        else:
            s = extract(snapshot, target, metadata)
        s['file'] = str(target.relative_to(folder))
        # Exclude initial state and heads within 2 cm of the upper electrode.
        log = np.atleast_2d(np.loadtxt(folder/'output/streamer_log.txt', skiprows=1))
        row = log[np.argmin(abs(log[:, 1]-s['time_s']))]
        assert abs(row[1]-s['time_s']) < 1e-14
        s.update(head_z_m=float(row[25]), eligible_for_training=bool(s['time_s'] > 0 and row[25] < .08))
        np.testing.assert_allclose(s['electron_number'], row[4], rtol=2e-7)
        s['native_charge_C'] = float(row[6]*1.602176634e-19)
        assert abs(s['net_charge_C']-s['native_charge_C']) < max(1e-18, abs(s['native_charge_C'])*2e-6)
        summaries.append(s)
    write_json(folder/'samples.json', summaries)
    return summaries


def run_one(row, threads):
    folder = ROOT/'runs'/row['id']
    status_path = folder/'status.json'
    if status_path.exists() and json.loads(status_path.read_text()).get('state') == 'complete':
        return row['id'], 'already_complete'
    if (ROOT/'STOP').exists():
        return row['id'], 'not_started_stop_requested'
    cfg = folder/'streamer.cfg'
    assert sha256(cfg) == row['config_sha256']
    status = dict(state='running', started_unix=time.time(), threads=threads)
    write_json(status_path, status)
    try:
        if shutil.disk_usage(ROOT).free < 80*1024**3:
            (ROOT/'STOP').touch()
            raise RuntimeError('Less than 80 GiB free; batch stopped before disk exhaustion')
        # Keep failed/interrupted attempts intact when resuming a trajectory.
        if (folder/'run.log').exists():
            archive = folder/'attempts'/str(time.time_ns())
            archive.mkdir(parents=True)
            for name in ['output', 'data', 'run.log', 'samples.json']:
                old = folder/name
                if old.exists():
                    old.rename(archive/name)
            (folder/'output').mkdir()
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS='1',
                   GFORTRAN_UNBUFFERED_ALL='y')
        with (folder/'run.log').open('w') as log:
            process = subprocess.Popen([str(EXE), str(cfg)], cwd=folder, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            status['pid'] = process.pid
            write_json(status_path, status)
            code = process.wait()
        if code:
            raise RuntimeError(f'Solver exited {code}; see run.log')
        text = (folder/'run.log').read_text()
        rows = np.atleast_2d(np.loadtxt(folder/'output/streamer_log.txt', skiprows=1))
        assert np.isfinite(rows).all(), 'Nonfinite solver diagnostics'
        reached_time = rows[-1, 1] >= row['end_time_s']-1e-14
        reached_head = 'Streamer reached its desired length' in text
        assert reached_time or reached_head, 'Solver exited without requested stop condition'
        status['state'] = 'exporting'
        write_json(status_path, status)
        samples = export_run(folder, row)
        # Silo files are intermediate outputs. HDF5 retains every interior cell
        # of all training fields at float64 precision. Retain the last Silo as
        # an independent reference after all per-snapshot validations pass.
        intermediates = sorted((folder/'output').glob('streamer_*.silo'))
        for path in intermediates[:-1]:
            path.unlink()
        status.update(state='complete', final_time_s=samples[-1]['time_s'],
                      snapshots=len(samples), accepted_snapshots=sum(s['eligible_for_training'] for s in samples),
                      stop_reason='head_length' if reached_head else 'time_limit')
    except Exception as exc:
        status.update(state='failed', error=str(exc))
    status['elapsed_s'] = time.time()-status['started_unix']
    write_json(status_path, status)
    return row['id'], status['state']


def run_batch(args):
    # flock prevents overlapping launchers from overwriting the same trajectories.
    with (ROOT/'batch.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((ROOT/'manifest.json').read_text())
        assert sha256(EXE) == manifest['executable_sha256'], 'Solver changed since preparation'
        assert sha256(SOLVER/'transport_data/air_light_example_v0.txt') == manifest['transport_sha256']
        assert args.workers > 0 and args.threads > 0
        if (ROOT/'STOP').exists():
            raise RuntimeError('STOP marker exists; resolve the stop reason before resuming')
        rows = manifest['runs']
        if args.ids:
            rows = [r for r in rows if r['id'] in args.ids]
            assert len(rows) == len(args.ids)
        else:
            # First wave covers both signs and the extremes of the parameter range.
            first_ids = [20, 65, 0, 45, 8, 53, 44, 89]
            first = [rows[i] for i in first_ids]
            others = [r for i, r in enumerate(rows) if i not in first_ids]
            np.random.default_rng(20261105).shuffle(others)
            rows = first + others
        batch = dict(pid=os.getpid(), started_unix=time.time(), state='running',
                     workers=args.workers, threads=args.threads, selected_runs=len(rows),
                     execution_order=[r['id'] for r in rows])
        write_json(ROOT/'batch.json', batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, r, args.threads) for r in rows]
            for f in concurrent.futures.as_completed(futures):
                print(time.strftime('%Y-%m-%d %H:%M:%S'), *f.result(), flush=True)
        counts = status()
        batch.update(state='finished' if counts.get('complete', 0) == len(manifest['runs']) else 'incomplete',
                     finished_unix=time.time(), counts=counts)
        write_json(ROOT/'batch.json', batch)


def status():
    manifest = json.loads((ROOT/'manifest.json').read_text())
    counts = {}
    for r in manifest['runs']:
        path = ROOT/'runs'/r['id']/'status.json'
        state = json.loads(path.read_text())['state'] if path.exists() else 'pending'
        counts[state] = counts.get(state, 0)+1
    print(json.dumps(counts, indent=2))
    return counts


def gaussian_noisy_charge(fields, p, rng):
    """Paper Eq. 7 on an already uniform grid; do not apply before AMR remapping.

    Pass a dict/HDF5 group containing electron_density and the four ion species.
    Velocity targets remain the clean fluid velocities. This is synthetic
    training noise, not a simulated noisy velocity or a PIC trajectory.
    """
    if p <= 0:
        raise ValueError('p must be positive')
    names = [('electron_density', -1), ('N2_plus_density', 1),
             ('O2_plus_density', 1), ('O_minus_density', -1), ('O2_minus_density', -1)]
    noisy = None
    for name, sign in names:
        n = np.asarray(fields[name])
        perturbed = sign*n*(1+rng.normal(size=n.shape)/np.sqrt(p))
        noisy = perturbed if noisy is None else noisy+perturbed
    return 1.602176634e-19*noisy


def uniform(source, destination, fields):
    with h5py.File(source) as inp, h5py.File(destination, 'w') as out:
        for k, v in inp.attrs.items():
            out.attrs[k] = v
        out.attrs['array_order'] = 'z,r'
        out.attrs['remap'] = 'piecewise constant; no invented subcell detail'
        origins, spacing = inp['block_origin_r_z'][:], inp['block_spacing_r_z'][:]
        shapes, offsets = inp['block_shapes_r_z'][:], inp['block_offsets'][:]
        for name in fields:
            vals = inp[name][:]
            grids = []
            for origin, dr, nc, lo, hi in zip(origins, spacing, shapes, offsets[:-1], offsets[1:]):
                values = vals[lo:hi].reshape(nc)
                faces = [a + np.arange(n+1)*d for a, d, n in zip(origin, dr, nc)]
                g = dict(n_dims=2, dims=nc+1, ilo=np.zeros(2, dtype=int), ihi=nc,
                         coords=faces, coords_cc=[.5*(x[:-1]+x[1:]) for x in faces], values=values)
                g.update(get_grid_properties(g))
                grids.append(g)
            domain = get_domain_properties(grids)
            a, (r, z) = get_uniform_data(grids, domain, 1536, interpolation='nearest',
                                        axisymmetric=True, quiet=True)
            assert a.shape == (1536, 10240) and np.isfinite(a).all()
            ds = out.create_dataset(name, data=a.T, compression='gzip', compression_opts=1, shuffle=True)
            ds.attrs['units'] = inp[name].attrs['units']
        out.create_dataset('r', data=r).attrs['units'] = 'm'
        out.create_dataset('z', data=z).attrs['units'] = 'm'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('prepare')
    sub.add_parser('status')
    p = sub.add_parser('run')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--ids', nargs='+')
    p = sub.add_parser('export')
    p.add_argument('folder', type=Path)
    p = sub.add_parser('uniform')
    p.add_argument('source', type=Path)
    p.add_argument('destination', type=Path)
    p.add_argument('--fields', nargs='+', default=['charge_density', 'electron_velocity_r', 'electron_velocity_z'])
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare()
    elif args.command == 'run':
        run_batch(args)
    elif args.command == 'status':
        status()
    elif args.command == 'export':
        print(json.dumps(export_run(args.folder, {}), indent=2))
    elif args.command == 'uniform':
        uniform(args.source, args.destination, args.fields)
