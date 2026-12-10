"""NumPy data transforms and cylindrical face-current reference calculations."""
import numpy as np

DATA_VERSION = 'charge_only_v2'


def add_noise(data, p=10, rng=None):
    """Noise scalar charge fields, or only channel zero of [..., rho/vr/vz]."""
    if p <= 0:
        raise ValueError('p must be positive')
    data = np.asarray(data)
    if data.ndim not in (2, 3, 4) or (data.ndim != 2 and data.shape[-1] != 3):
        raise ValueError('Expected a 2D charge field or channels-last rho/vr/vz')
    noisy = np.array(data, dtype=np.result_type(data.dtype, np.float32), copy=True)
    charge = noisy if data.ndim == 2 else noisy[..., 0]
    normal = np.random.normal(size=charge.shape) if rng is None else rng.standard_normal(charge.shape)
    charge *= 1 + normal / np.sqrt(p)
    return noisy


def numpy_cell_currents(rho, velocity, radius_m, dz):
    """Return incoming, outgoing, net outward current (A) for each annular cell.

    Cell-centered J=rho*v is averaged to shared interior faces. The axis has
    zero area; other exterior faces use their nearest cell's J (zero-gradient
    extrapolation). For slab use, callers supply a z halo and discard its cells.
    """
    h,w = rho.shape
    jr,jz = rho*velocity[...,0],rho*velocity[...,1]
    dr = radius_m/w
    r_faces = np.arange(w+1,dtype=np.float64)*dr
    radial_area = 2*np.pi*r_faces*dz
    axial_area = np.pi*dr**2*(2*np.arange(w,dtype=np.float64)+1)
    fr = np.concatenate([jr[:,:1], .5*(jr[:,:-1]+jr[:,1:]), jr[:,-1:]],axis=1)*radial_area
    fz = np.concatenate([jz[:1], .5*(jz[:-1]+jz[1:]), jz[-1:]],axis=0)*axial_area
    faces = (-fr[:,:-1],fr[:,1:],-fz[:-1],fz[1:])
    outgoing = sum(np.maximum(f,0) for f in faces)
    incoming = sum(np.maximum(-f,0) for f in faces)
    return incoming,outgoing,outgoing-incoming
