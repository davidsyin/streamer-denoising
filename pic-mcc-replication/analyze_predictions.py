"""Compare matched PIC evolutions initialized from the user's prediction arrays."""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'runtime/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(HERE/'runtime/cache'))
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')

import h5py
import numpy as np
import tomli
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read_final(directory):
    with h5py.File(directory / 'final.h5') as f:
        data = {k: f[k][:] for k in
                ('r', 'z', 'rho_raw', 'electric_field_r', 'electric_field_z')}
        data['time'] = float(f.attrs['time_since_switch_s'])
        for key in ('rho_raw', 'electric_field_r', 'electric_field_z'):
            assert data[key].shape == (10240, 1536), (key, data[key].shape)
            assert np.isfinite(data[key]).all(), key
        volume = 2 * np.pi * data['r'] * np.diff(data['r'])[0] * np.diff(data['z'])[0]
        data['charge'] = float(np.sum(data['rho_raw'] * volume))
        np.testing.assert_allclose(data['charge'], f.attrs['charge_raw_C'], rtol=1e-9, atol=1e-20)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--batch', default='')
    args = parser.parse_args()
    prefix = f'restormer_{args.batch}_sample{args.index}' if args.batch else f'restormer_sample{args.index}'
    manifest = json.loads((HERE / 'inputs' / prefix / 'manifest.json').read_text())
    runs = {v['variant']: v for v in manifest['runs']}
    reference = read_final(HERE / 'runs' / runs['label']['run_name'])
    r, z = reference['r'], reference['z']
    volume = 2 * np.pi * r * np.diff(r)[0] * np.diff(z)[0]
    # Use the actual source streamer head, rather than the crop from an unrelated run.
    with h5py.File(HERE / 'inputs' / prefix / 'label.h5') as f:
        initial_label = f['group1/charge_density'][:]
    head_z = z[np.argmax(np.max(np.abs(initial_label), axis=1))]
    cropz = np.abs(z - head_z) <= .005
    cropr = r <= .005
    e_reference = sum(np.sum(reference[k] ** 2 * volume)
                      for k in ('electric_field_r', 'electric_field_z'))
    suite = HERE / (f'prediction-suite-{args.batch}' if args.batch else 'prediction-suite')
    out = suite / f'sample{args.index}'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(runs), figsize=(5*len(runs), 7), constrained_layout=True)
    curves, axs = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)
    report = dict(index=args.index, source_run=manifest['source_run'],
                  reference='PIC evolution initialized from label, at the same elapsed time',
                  note='One matched Monte Carlo realization; not a convergence or high-PPC accuracy study.',
                  runs={})
    limit = float(np.max(np.abs(initial_label[np.ix_(cropz, cropr)])))
    for ax, (variant, record) in zip(axes, runs.items()):
        directory = HERE / 'runs' / record['run_name']
        data = reference if variant == 'label' else read_final(directory)
        np.testing.assert_allclose(data['time'], 20e-12, rtol=0, atol=1e-24)
        np.testing.assert_array_equal(data['r'], r)
        np.testing.assert_array_equal(data['z'], z)
        delta_q = data['rho_raw'] - reference['rho_raw']
        e_error = sum(np.sum((data[k] - reference[k]) ** 2 * volume)
                      for k in ('electric_field_r', 'electric_field_z'))
        timeline = []
        for path in sorted(directory.glob('*.h5')):
            with h5py.File(path) as f:
                timeline.append(dict(time_s=float(f.attrs['time_since_switch_s']),
                                     charge_C=float(f.attrs['charge_raw_C'])))
        timeline.sort(key=lambda v: v['time_s'])
        with (directory / 'initial-charge-validation.toml').open('rb') as f:
            audit = tomli.load(f)
        assert audit['max_abs_error_C_m3'] <= audit['tolerance_C_m3']
        report['runs'][variant] = dict(
            input_charge_C=record['total_charge_C'], initial_charge_audit=audit,
            final_time_s=data['time'], final_charge_C=data['charge'],
            final_charge_change_C=data['charge'] - record['total_charge_C'],
            final_charge_error_vs_label_C=data['charge'] - reference['charge'],
            final_charge_RMSE_C_m3=float(np.sqrt(np.mean(delta_q ** 2))),
            final_charge_volume_weighted_RMSE_C_m3=float(np.sqrt(np.sum(delta_q ** 2 * volume) / (volume.sum() * len(z)))),
            final_field_volume_weighted_relative_L2=float(np.sqrt(e_error / e_reference)),
            timeline=timeline)
        image = ax.imshow(data['rho_raw'][np.ix_(cropz, cropr)], origin='lower',
                          extent=[r[cropr][0]*1000, r[cropr][-1]*1000,
                                  z[cropz][0]*1000, z[cropz][-1]*1000],
                          aspect='auto', cmap='RdBu_r', vmin=-limit, vmax=limit)
        ax.set(title=variant, xlabel='r (mm)', ylabel='z (mm)')
        axs[0].plot(z[cropz]*1000, np.hypot(data['electric_field_r'][cropz, 0],
                   data['electric_field_z'][cropz, 0])/1e5, label=variant)
        axs[1].plot(z[cropz]*1000, np.sum(data['rho_raw'][cropz] * (2*np.pi*r*np.diff(r)[0]), axis=1)*1e9, label=variant)
        axs[2].plot([v['time_s']*1e12 for v in timeline],
                    [v['charge_C']*1e9 for v in timeline], '-o', label=variant)
    fig.colorbar(image, ax=axes.tolist(), label='Charge density (C/m³), common source-label scale')
    fig.suptitle(f'Sample {args.index}: PIC charge after 20 ps; full-resolution head crop')
    fig.savefig(out / 'charge.png', dpi=160)
    for ax, title, xlabel, ylabel in zip(axs,
            ('Near-axis electric field at 20 ps', 'Charge per axial length at 20 ps', 'Total cylindrical charge'),
            ('z (mm)', 'z (mm)', 'Time after initialization (ps)'),
            ('|E| (kV/cm)', 'Charge (nC/m)', 'Charge (nC)')):
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(alpha=.2)
        ax.legend()
    curves.savefig(out / 'evolution.png', dpi=160)
    plt.close('all')
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f'Comparison saved to {out}', flush=True)


if __name__ == '__main__':
    main()
