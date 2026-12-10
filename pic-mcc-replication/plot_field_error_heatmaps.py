"""Figure-7-style absolute vector electric-field error maps at the 20 ps endpoint."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
SUITE=HERE/'reference-suite-100-400'
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'runtime/matplotlib'))
os.environ.setdefault('XDG_CACHE_HOME',str(HERE/'runtime/cache'))
import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.backends.backend_pdf import PdfPages

VARIANTS=('pred','pred_cc','pred_corrected')
LABELS={'pred':'pred (Restormer)', 'pred_cc':'pred_cc (CC)',
        'pred_corrected':'pred_corrected (Restormer + charge correction)'}


def load_sample(index):
    manifest=json.loads((HERE/'inputs'/f'restormer_newfiles_20261128_sample{index}'/'manifest.json').read_text())
    files={v['variant']:HERE/'runs'/v['run_name']/'final.h5' for v in manifest['runs']}
    refpath=HERE/'runs'/f'reference_sample{index}_ppc400_20ps'/'final.h5'
    with h5py.File(Path(manifest['electron_density_file']).parent/'label.h5') as f:
        head_index=int(np.argmax(np.max(np.abs(f['group1/charge_density'][:]),axis=1)))
    with h5py.File(refpath) as ref:
        np.testing.assert_allclose(ref.attrs['time_since_switch_s'],20e-12,rtol=0,atol=1e-24)
        r,z=ref['r'][:],ref['z'][:]
        head_z=float(z[head_index])
        zi=np.flatnonzero(np.abs(z-head_z)<=.007)
        ri=np.flatnonzero(r<=.004)
        zs=slice(zi[0],zi[-1]+1);rs=slice(ri[0],ri[-1]+1)
        ref_er,ref_ez=(ref[k][zs,rs] for k in ('electric_field_r','electric_field_z'))
        assert ref['electric_field_r'].shape==(10240,1536)
        errors={}
        for variant in VARIANTS:
            with h5py.File(files[variant]) as pred:
                np.testing.assert_array_equal(pred['r'][:],r)
                np.testing.assert_array_equal(pred['z'][:],z)
                np.testing.assert_allclose(pred.attrs['time_since_switch_s'],ref.attrs['time_since_switch_s'],rtol=0,atol=1e-24)
                delta_r=pred['electric_field_r'][zs,rs]-ref_er
                delta_z=pred['electric_field_z'][zs,rs]-ref_ez
                error=np.hypot(delta_r,delta_z)
                assert np.isfinite(error).all() and (error>=0).all()
                errors[variant]=error
        dr,dz=float(np.diff(r)[0]),float(np.diff(z)[0])
        extent=[(z[zi[0]]-dz/2)*100,(z[zi[-1]]+dz/2)*100,
                (r[ri[0]]-dr/2)*100,(r[ri[-1]]+dr/2)*100]
        return dict(index=index,errors=errors,r=r[rs],z=z[zs],extent=extent,
                    source_run=manifest['source_run'],field_kV_cm=manifest['field_kV_cm'],
                    head_z_m=head_z,reference_file=str(refpath),
                    candidate_files={k:str(files[k]) for k in VARIANTS})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--indices',nargs='+',type=int)
    parser.add_argument('--vmin',type=float,default=1e4)
    parser.add_argument('--vmax',type=float,default=1e7)
    args=parser.parse_args()
    if not 0<args.vmin<args.vmax:parser.error('Require 0 < vmin < vmax')
    ready=[]
    for path in SUITE.glob('reference_sample*_ppc400_20ps.json'):
        status=json.loads(path.read_text())
        if status['status'].startswith('complete'):
            ready.append(int(path.stem.split('_')[1][6:]))
    indices=sorted(ready if args.indices is None else args.indices)
    if not indices or any(i not in ready for i in indices):
        parser.error('Every selected sample must have a completed 400-PPC reference')
    out=SUITE/'field-error-heatmaps';out.mkdir(exist_ok=True)
    cmap=LinearSegmentedColormap.from_list('paper_error',
            ['black','#000060','#0000ff','#c600e8','#ff6680','#ffff00','white'])
    cmap.set_under('black');cmap.set_over('white')
    norm=LogNorm(vmin=args.vmin,vmax=args.vmax,clip=False)
    samples=[];metadata=[]
    with PdfPages(out/'electric_field_error_vs_400ppc.pdf') as pdf:
        for index in indices:
            sample=load_sample(index);samples.append(sample)
            fig,axes=plt.subplots(3,1,figsize=(11,8.4),sharex=True,sharey=True,
                                  layout='constrained')
            for ax,variant in zip(axes,VARIANTS):
                # Native cells: transpose [z,r] to put z horizontally, like Fig. 7.
                image=ax.imshow(sample['errors'][variant].T,origin='lower',
                                extent=sample['extent'],aspect='equal',interpolation='nearest',
                                cmap=cmap,norm=norm,rasterized=True)
                ax.text(.985,.94,LABELS[variant],transform=ax.transAxes,ha='right',va='top',
                        color='white',fontsize=11,bbox=dict(facecolor='black',alpha=.7,edgecolor='none',pad=3))
                ax.set_ylabel('r (cm)')
            axes[-1].set_xlabel('z (cm)')
            colorbar=fig.colorbar(image,ax=axes,location='right',shrink=.85,pad=.025,extend='both')
            colorbar.set_label(r'$\|\mathbf{E}-\mathbf{E}_{400}\|$ (V/m)',fontsize=12)
            sign='positive' if sample['field_kV_cm']>0 else 'negative'
            fig.suptitle(f'Sample {index} · {sample["source_run"]} · {sign} streamer\n'
                         'Electric-field error at 20 ps · 10-PPC candidates vs 400-PPC label reference',fontsize=12)
            fig.savefig(out/f'sample{index}_field_error.png',dpi=220)
            fig.savefig(out/f'sample{index}_field_error.pdf',dpi=220)
            pdf.savefig(fig,dpi=220);plt.close(fig)
            np.savez_compressed(out/f'sample{index}_error_data.npz',r_m=sample['r'],z_m=sample['z'],
                                **{f'{k}_error_V_m':v for k,v in sample['errors'].items()})
            metadata.append({**{k:sample[k] for k in ('index','source_run','field_kV_cm','head_z_m','reference_file','candidate_files')},
                'extent_cm_z_min_z_max_r_min_r_max':sample['extent'],
                'shape_z_r':list(next(iter(sample['errors'].values())).shape),
                'error_statistics':{k:dict(min_V_m=float(v.min()),max_V_m=float(v.max()),
                    fraction_below_color_min=float(np.mean(v<args.vmin)),
                    fraction_above_color_max=float(np.mean(v>args.vmax))) for k,v in sample['errors'].items()}})
            print(f'Generated sample {index}',flush=True)
    fig,axes=plt.subplots(len(samples),3,figsize=(16,2.1*len(samples)+.7),squeeze=False,layout='constrained')
    for row,sample in zip(axes,samples):
        for ax,variant in zip(row,VARIANTS):
            image=ax.imshow(sample['errors'][variant].T,origin='lower',extent=sample['extent'],
                            interpolation='nearest',aspect='equal',norm=norm,cmap=cmap,rasterized=True)
            ax.set_xlabel('z (cm)',fontsize=9);ax.tick_params(labelsize=8)
        row[0].set_ylabel(f'Sample {sample["index"]}\nr (cm)',fontsize=10)
    for ax,variant in zip(axes[0],VARIANTS):ax.set_title(variant)
    fig.colorbar(image,ax=axes.ravel().tolist(),shrink=.8,pad=.015,extend='both',
                 label=r'$\|\mathbf{E}-\mathbf{E}_{400}\|$ (V/m)')
    fig.suptitle('20 ps electric-field error · shared logarithmic scale · native cells, no smoothing')
    fig.savefig(out/'all_samples_field_error.png',dpi=200)
    fig.savefig(out/'all_samples_field_error.pdf',dpi=200);plt.close(fig)
    report=dict(generated_utc=datetime.now(timezone.utc).isoformat(),
                quantity='sqrt((Er-Er_400)^2 + (Ez-Ez_400)^2)',units='V/m',
                spatial_weighting='None: pointwise field errors, not volume-weighted integrals',
                candidate_ppc=10,reference_ppc=400,time_since_switch_s=20e-12,
                color_scale='logarithmic',vmin_V_m=args.vmin,vmax_V_m=args.vmax,
                under_color='black',over_color='white',
                crop='r <= 4 mm; z within 7 mm of initial label peak absolute charge',
                method='Compute native cell-centered vector differences, transpose for display, nearest interpolation',
                context='Denoising is used in initial charge only; it is not reapplied during these PIC continuations',
                paper_comparison='Figure 7 plots the same vector norm at 0.6 ns; these simulations stop at 0.02 ns',
                samples=metadata)
    (out/'metadata.json').write_text(json.dumps(report,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()
