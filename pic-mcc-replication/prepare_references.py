"""Prepare label-initialized PPC references without changing grid or physics."""
import json
import re
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
DEST = HERE / 'reference-suite-100-400'
PPCS = (100, 200, 300, 400)


def main():
    DEST.mkdir(exist_ok=False)
    records = []
    for index in range(20):
        source = HERE / 'inputs' / f'restormer_newfiles_20261128_sample{index}' / 'manifest.json'
        manifest = json.loads(source.read_text())
        label = next(r for r in manifest['runs'] if r['variant'] == 'label')
        with h5py.File(manifest['electron_density_file']) as f:
            ne = f['group1/electron_density'][:]
            r, z = f['r'][:], f['z'][:]
        physical_per_cell = ne * (2*np.pi*r*np.diff(r)[0]*np.diff(z)[0])
        for ppc in PPCS:
            # NoiselessInitSampling uses unit particles below target, and target
            # weighted particles otherwise. Random rounding is unbiased.
            count = float(np.minimum(physical_per_cell, ppc).sum())
            # Budget vector growth, simultaneous AoS/SoA storage, field arrays,
            # sampling audit, photons and allocator overhead; this is an estimate.
            peak_gib = count*176/2**30 + 16
            # Retain the earlier 10/15 target/threshold ratio.
            nmax = 3*ppc//2
            capacity = int(np.ceil(3*count + 10_000_000))
            name = f'reference_sample{index}_ppc{ppc}_20ps'
            config = HERE / 'configs' / f'{name}.toml'
            if config.exists():
                raise FileExistsError(config)
            text = Path(label['config']).read_text()
            for key, value in [('ntarget',ppc), ('nmax',nmax), ('maxp',capacity)]:
                text = re.sub(rf'^{key} = .*$', f'{key} = {value}', text, flags=re.M)
            text += '\nfinal_only = true\n'
            config.write_text(text)
            record = dict(sample_index=index, ppc=ppc, nmax=nmax, run_name=name,
                          config=str(config), source_manifest=str(source),
                          label_sha256=label['sha256'], estimated_initial_particles=count,
                          estimated_peak_GiB=peak_gib, max_particles_per_species=capacity,
                          status='queued' if peak_gib<=150 else 'blocked_memory_preflight')
            if peak_gib>150:
                record['reason']='Estimated peak exceeds 150 GiB run budget on 188 GiB host; requested PPC retained'
            records.append(record)
    plan = dict(records=records, ppcs=list(PPCS), source_batch='newfiles_20261128',
                time_since_switch_s=20e-12, grid_z_r=[10240,1536],
                concurrency=1, memory_budget_GiB=150,
                reference='Label charge and matched fluid electron density; zero initial velocities; no denoising')
    (DEST/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    for r in records:
        (DEST/f'{r["run_name"]}.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(dict(total=len(records),queued=sum(r['status']=='queued' for r in records),
                         blocked=sum(r['status']!='queued' for r in records)),indent=2))


if __name__ == '__main__':
    main()
