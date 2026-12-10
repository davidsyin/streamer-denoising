"""Compare completed full-grid runs; this is not a high-PPC accuracy reference."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', help='Names below runs/')
    parser.add_argument('--output', default='comparison')
    args = parser.parse_args()
    out = HERE / args.output
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    report = {}
    final_times = []
    images = []
    for name in args.runs:
        directory = HERE / 'runs' / name
        final = directory / 'final.h5'
        if not final.exists():
            raise FileNotFoundError(f'Run has no final output: {directory}')
        records = []
        for p in sorted(directory.glob('*.h5')):
            with h5py.File(p) as f:
                records.append({k: float(f.attrs[k]) for k in [
                    'time_since_switch_s', 'charge_raw_C', 'charge_filtered_C']})
        records.sort(key=lambda r: r['time_since_switch_s'])
        with h5py.File(final) as f:
            r, z = f['r'][:], f['z'][:]
            raw, pred = f['rho_raw'][:], f['rho_filtered'][:]
            er, ez = f['electric_field_r'][:], f['electric_field_z'][:]
            for a in (raw, pred, er, ez):
                assert a.shape == (10240, 1536) and np.isfinite(a).all()
            final_t = float(f.attrs['time_since_switch_s'])
            final_times.append(final_t)
            volume = 2*np.pi*r*np.diff(r)[0]*np.diff(z)[0]
            raw_q = float(np.sum(raw * volume))
            pred_q = float(np.sum(pred.astype(np.float64) * volume))
            np.testing.assert_allclose([raw_q, pred_q],
                                       [f.attrs['charge_raw_C'], f.attrs['charge_filtered_C']],
                                       rtol=1e-9, atol=1e-20)
            record = dict(final_time_since_switch_s=final_t,
                          final_raw_charge_C=raw_q, final_filtered_charge_C=pred_q,
                          final_filter_charge_change_C=pred_q-raw_q,
                          final_filter_relative_charge_change=(pred_q-raw_q)/raw_q,
                          peak_field_V_m=float(np.hypot(er,ez).max()), timeline=records)
            label = name.replace('fullgrid_', '').replace('_fixed','')
            mask = (z >= .025) & (z <= .05)
            ax[0,0].plot(z[mask]*1000, np.hypot(er[mask,0],ez[mask,0])/1e5, label=label)
            cross_charge = np.sum(pred * (2*np.pi*r*np.diff(r)[0]),axis=1)
            ax[0,1].plot(z[mask]*1000, cross_charge[mask]*1e9, label=label)
            ts = [v['time_since_switch_s']*1e12 for v in records]
            ax[1,0].plot(ts, [v['charge_raw_C']*1e9 for v in records], '-o', label=label)
            ax[1,1].plot(ts, [(v['charge_filtered_C']-v['charge_raw_C'])*1e9 for v in records], '-o',label=label)
            cropz=(z>=.03)&(z<=.045)
            cropr=r<=.005
            images.append((label,pred[np.ix_(cropz,cropr)],z[cropz],r[cropr]))
        report[name]=record
    np.testing.assert_allclose(final_times, final_times[0],rtol=0,atol=1e-24)
    for a,title,xlabel,ylabel in [
        (ax[0,0],'Final near-axis electric field','z (mm)','|E| (kV/cm)'),
        (ax[0,1],'Final charge per axial length','z (mm)','Charge (nC/m)'),
        (ax[1,0],'Raw charge in the domain','Time after PIC switch (ps)','Charge (nC)'),
        (ax[1,1],'Instantaneous charge change from filtering','Time after PIC switch (ps)','Filtered minus raw (nC)'),
    ]:
        a.set(title=title,xlabel=xlabel,ylabel=ylabel)
        a.grid(alpha=.2);a.legend()
    fig.suptitle('Independent Afivo → MCStreamer; full grid; collision removal fix\n'
                 'Short evolution test — no high-PPC reference or accuracy claim')
    fig.savefig(out/'evolution.png',dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,len(images),figsize=(5*len(images),7),squeeze=False,constrained_layout=True)
    # A shared fixed scale exposes noise and overshoot; large values saturate.
    for a,(label,q,z,r) in zip(axes[0],images):
        m=a.imshow(q,origin='lower',extent=[r[0]*1000,r[-1]*1000,z[0]*1000,z[-1]*1000],
                   vmin=-.8,vmax=.8,cmap='RdBu_r',aspect='auto')
        a.set(title=label,xlabel='r (mm)',ylabel='z (mm)')
    fig.colorbar(m,ax=axes[0].tolist(),label='Physical charge density (C/m³); clipped at ±0.8')
    fig.suptitle(f'PIC charge after {final_times[0]*1e12:g} ps; native-grid head crop')
    fig.savefig(out/'charge.png',dpi=160)
    plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
