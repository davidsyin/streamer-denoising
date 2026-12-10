"""Prepare matched PIC continuations of the user's unweighted prediction arrays."""
import argparse
import json
from pathlib import Path
import re
import sys
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT/'training-data-1000'
ARRAYS = ROOT/'training-restormer-full-grid'
# Notebook cell 3's recorded order, independently verified against each label below.
SOURCE_RUNS = dict(enumerate([
    'run_0345', 'run_0114', 'run_0784', 'run_0156', 'run_0958',
    'run_0360', 'run_0849', 'run_0234', 'run_0628', 'run_0515',
    'run_0282', 'run_0886', 'run_0127', 'run_0979', 'run_0602',
    'run_0499', 'run_0774', 'run_0034', 'run_0913', 'run_0014',
]))
sys.path.insert(0,str(DATA))
from dataset import uniform, sha256


def prepare(index, batch='', variants=('pred','pred_cc','label')):
    run = SOURCE_RUNS[index]
    uniform_source = DATA/'uniform'/run/'streamer_000001.h5'
    native = DATA/'runs'/run/'data/streamer_000001.h5'
    prefix = f'restormer_{batch}_sample{index}' if batch else f'restormer_sample{index}'
    folder = HERE/'inputs'/prefix
    folder.mkdir(exist_ok=False)
    label = np.load(ARRAYS/f'label_{index}.npy',allow_pickle=False)
    with h5py.File(uniform_source) as f:
        assert np.array_equal(label,f['charge_density'][:]), 'Label does not match source'
        metadata = json.loads(f.attrs['run_metadata_json'])
        initial_time = float(f.attrs['time_s'])
    source_cfg = (DATA/'runs'/run/'streamer.cfg').read_text()
    temperature = float(re.search(r'^gas%temperature\s*=\s*(\S+)',source_cfg,re.M)[1])
    pressure = float(re.search(r'^gas%pressure\s*=\s*(\S+)',source_cfg,re.M)[1])*1e5
    common = folder/'electron_density.h5'
    # Use exactly the same conservative exporter used to create the label.
    uniform(native,common,['electron_density','charge_density'])
    with h5py.File(common,'r+') as f:
        assert np.array_equal(label,f['charge_density'][:]), 'Remapping changed the label'
        ne = f['electron_density'][:]
        assert np.isfinite(ne).all() and np.min(ne)>=0
        r,z = f['r'][:],f['z'][:]
        dr,dz = float(np.diff(r)[0]),float(np.diff(z)[0])
        volume = 2*np.pi*r*dr*dz
        electron_number = float(np.sum(ne*volume))
        reference = json.loads(f.attrs['validation_json'])['electron_number']
        assert np.isclose(electron_number,reference,rtol=1e-10)
        group = f.create_group('group1')
        group['electron_density'] = f['electron_density']
        group.attrs['x.delta'],group.attrs['y.delta'] = dr,dz
    records=[]
    template=(HERE/'configs/fullgrid_20ps_raw10_fixed.toml').read_text()
    for variant in variants:
        array_path=ARRAYS/f'{variant}_{index}.npy'
        source_hash=sha256(array_path)
        q=np.load(array_path,allow_pickle=False)
        assert q.shape==(10240,1536) and np.isfinite(q).all()
        dest=folder/f'{variant}.h5'
        with h5py.File(dest,'w') as f:
            g=f.create_group('group1')
            g.create_dataset('charge_density',data=q)
            g.attrs['x.delta'],g.attrs['y.delta']=dr,dz
            f.attrs['units']='C/m^3; physical unweighted density'
            f.attrs['source_npy']=str(array_path)
            f.attrs['source_sha256']=source_hash
            f.attrs['source_fluid_time_s']=initial_time
        assert sha256(array_path)==source_hash, f'Source changed during copying: {array_path}'
        if variant=='label':
            assert np.array_equal(q,label), 'Label changed since source verification'
        text=template
        text=re.sub(r'^eb = .*$',f'eb = {-metadata["field_kV_cm"]:.17g}',text,flags=re.M)
        text=re.sub(r'^nair = .*$',f'nair = {pressure/(1.380649e-23*temperature):.17g}',text,flags=re.M)
        text=re.sub(r'^ne_file = .*$',f'ne_file = "../inputs/{folder.name}/electron_density.h5"',text,flags=re.M)
        text=re.sub(r'^q_file = .*$',f'q_file = "../inputs/{folder.name}/{variant}.h5"',text,flags=re.M)
        text=text.replace('method = "poisson"','method = "noiseless"')
        text=re.sub(r'^initial_fluid_time_s = .*$',f'initial_fluid_time_s = {initial_time:.17g}',text,flags=re.M)
        text+='\nverify_initial_charge = true\n'
        text=text.replace('# Independent reproduction; Afivo initial state at 18 ns.',
                          f'# User {variant}_{index}.npy; matched {run} state at {initial_time:g} s.')
        config=HERE/'configs'/f'{prefix}_{variant}_20ps.toml'
        if config.exists():
            raise FileExistsError(config)
        config.write_text(text)
        record=dict(variant=variant,source_npy=str(array_path),sha256=source_hash,
                    shape_z_r=list(q.shape),dtype=str(q.dtype),
                    total_charge_C=float(np.sum(q.astype(np.float64)*volume)),
                    min_C_m3=float(q.min()),max_C_m3=float(q.max()),config=str(config),
                    run_name=config.stem)
        records.append(record)
    manifest=dict(index=index,batch=batch,source_run=run,source_native=str(native),
                  native_sha256=sha256(native),electron_number=electron_number,
                  initial_time_s=initial_time,field_kV_cm=metadata['field_kV_cm'],
                  pressure_Pa=pressure,temperature_K=temperature,
                  electron_density_file=str(common),runs=records,
                  initialization='Same electron samples and zero velocities; fixed net-ion charge compensates sampled electrons to preserve supplied rho cell by cell',
                  weighting='No input radial weighting or normalization; 2*pi*r*dr*dz is used only for integrals',
                  denoising_during_evolution=False)
    (folder/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--indices',nargs='+',type=int,choices=sorted(SOURCE_RUNS),default=[0])
    p.add_argument('--batch',default='')
    p.add_argument('--variants',nargs='+',choices=['pred','pred_cc','pred_corrected','label'],default=['pred','pred_cc','label'])
    args=p.parse_args()
    if args.batch and not re.fullmatch(r'[a-zA-Z0-9_-]+',args.batch):
        p.error('Batch must contain only letters, digits, underscores or hyphens')
    for index in args.indices:
        prepare(index,args.batch,args.variants)
