"""Export our independent Afivo state for MCStreamer, retaining cylindrical integrals."""
import argparse
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / 'fluid-stp-15kvcm/model-results/fluid_and_predictions.h5'


def coarsen(a, factor):
    nz, nr = a.shape
    assert nz % factor == nr % factor == 0
    r = np.arange(nr, dtype=np.float64) + .5
    weighted = (a * r).reshape(nz // factor, factor, nr // factor, factor).sum(axis=(1, 3))
    return weighted / (factor * r.reshape(-1, factor).sum(axis=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--factor', type=int, default=8)
    args = parser.parse_args()
    factor = args.factor
    if factor < 1 or factor > 64 or factor & (factor - 1):
        parser.error('factor must be a power of two between 1 and 64')
    out = HERE / 'inputs'
    out.mkdir(exist_ok=True)
    dest = out / f'afivo_18ns_factor{factor}.h5'
    if dest.exists():
        raise FileExistsError(dest)
    with h5py.File(SOURCE) as src:
        ne = src['electron_density'][:].astype(np.float64)
        rho = src['fluid_charge'][:].astype(np.float64)
        dr, dz = float(np.diff(src['r'][:])[0]), float(np.diff(src['z'][:])[0])
        assert np.isfinite(ne).all() and np.isfinite(rho).all()
        assert ne.min() >= 0, 'Negative electron density cannot be Poisson sampled'
        r = (np.arange(ne.shape[1]) + .5) * dr
        volume = 2 * np.pi * r * dr * dz
        totals = [float(np.sum(a * volume)) for a in (ne, rho)]
        coarse_ne, coarse_rho = [coarsen(a, factor) for a in (ne, rho)]
        nz, nr = coarse_ne.shape
        cdr, cdz = dr * factor, dz * factor
        cr = (np.arange(nr) + .5) * cdr
        cz = (np.arange(nz) + .5) * cdz
        cvolume = 2 * np.pi * cr * cdr * cdz
        coarse_totals = [float(np.sum(a * cvolume)) for a in (coarse_ne, coarse_rho)]
        for a, b in zip(totals, coarse_totals):
            assert np.isclose(a, b, rtol=1e-12, atol=1e-24)
        with h5py.File(dest, 'w') as f:
            # HDF5.jl reverses dimensions: Python [z,r] reads as Julia [r,z].
            g = f.create_group('group1')
            g.create_dataset('electron_density', data=coarse_ne)
            g.create_dataset('charge_density', data=coarse_rho)
            g.attrs['x.delta'], g.attrs['y.delta'] = cdr, cdz
            f.create_dataset('r', data=cr)
            f.create_dataset('z', data=cz)
            f.attrs['source'] = str(SOURCE)
            f.attrs['time_s'] = 18e-9
            f.attrs['coarsening_factor'] = factor
            f.attrs['origin'] = 'Independent Afivo simulation, not the authors fluid state'
    digest = hashlib.sha256()
    with dest.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    report = dict(source=str(SOURCE), output=str(dest), coarsening_factor=factor,
                  shape_z_r=[nz, nr], spacing_m=[cdz, cdr],
                  electron_number=totals[0], total_charge_C=totals[1],
                  coarse_electron_number=coarse_totals[0], coarse_total_charge_C=coarse_totals[1],
                  output_sha256=digest.hexdigest())
    (out / f'provenance_factor{factor}.json').write_text(json.dumps(report, indent=2) + '\n')
    cfgdir = HERE / 'configs'
    cfgdir.mkdir(exist_ok=True)
    # Three controls for a pilot, plus the paper's high-PPC reference configuration.
    for name, target, maximum, denoiser in [
        ('raw10', 10, 15, 'none'), ('cc10', 10, 15, 'released_cc'),
        ('gaussian10', 10, 15, 'gaussian'), ('reference360', 360, 440, 'none'),
    ]:
        # Keep a generous but explicit capacity; never allocate upstream's 2e9 by default.
        capacity = max(5_000_000, 3 * nr * nz * target)
        text = f'''# Independent reproduction; Afivo initial state at 18 ns.
# factor={factor}; a coarsened grid is a workflow test, not a converged paper result.
eb = 15.0
field_units = "kV/cm"
nair = {101325 / (1.380649e-23 * 273.15):.17g}
n = 10000
maxp = {capacity}
ntarget = {target}
nmax = {maximum}
dt = 1e-12
tmax = 1e-10
rng_seed = 1
poisson_levels = {9 - int(np.log2(factor))}
cross_sections = ["../../mcstreamer/MCStreamer/data/LXCat-June2013.json", "../../mcstreamer/MCStreamer/data/photo.json"]

[domain]
R = 0.015
L = 0.1
M = {nr}
N = {nz}

[photoionization]
photon_weight = 1.0
photon_multiplier = 1000.0

[init_files]
ne_file = "../inputs/{dest.name}"
q_file = "../inputs/{dest.name}"
method = "poisson"
format = "am"

[seed]
z0 = 0.02
w = 0.001

[interval]
poisson = 1e-12
resample = 1e-12
output = 2e-11

[replication]
denoiser = "{denoiser}"
gaussian_sigma_m = 29.4e-6
initial_fluid_time_s = 18e-9
'''
        (cfgdir / f'factor{factor}_{name}.toml').write_text(text)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
