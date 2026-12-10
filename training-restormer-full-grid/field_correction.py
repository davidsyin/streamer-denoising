"""Charge-conserving correction optimized in electric-field space.

Arrays are physical rho [z,r] in C/m^3, NOT radius-weighted charge.
The default objective is minimum field *perturbation*, not error to an unknown
truth. Pass reference_rho explicitly for reference-assisted benchmark fitting.
Optimization is over nonnegative mixtures of spatial charge profiles; it never
creates cancelling positive/negative corrections just to game the objective.
"""
from pathlib import Path
import tempfile

import numpy as np
from scipy.fft import dst, idst
from scipy.linalg import solve_banded
from scipy.optimize import minimize
from scipy.special import ive, kve

EPS0 = 8.854187817620389e-12  # Same constant as the installed MCStreamer.


class CylindricalField:
    """Direct version of MCStreamer's two-stage solve_freebc! Poisson solve.

    Zero perturbation potential at z=0,L; symmetry at r=0; upstream open radial
    boundary at r=R. Returns the same averages of face fields as export_fields.
    Background E cancels in field differences and is deliberately omitted.
    The installed MCStreamer stencil requires equal dr and dz.
    """
    def __init__(self, shape, radius=0.015, length=0.1):
        self.shape = tuple(shape)
        if len(self.shape) != 2 or min(self.shape) < 2:
            raise ValueError('Expected a [z,r] grid with at least two cells per axis')
        self.nz, self.nr = self.shape
        self.radius, self.length = float(radius), float(length)
        self.dr, self.dz = radius / self.nr, length / self.nz
        if min(self.dr, self.dz) <= 0 or not np.isclose(self.dr, self.dz, rtol=1e-10, atol=0):
            raise ValueError('MCStreamer requires equal positive dr and dz')
        r = (np.arange(self.nr) + .5) * self.dr
        self.volumes = 2 * np.pi * r * self.dr * self.dz
        self.upper = 1 + 1 / (2 * np.arange(self.nr) + 1)
        self.lower = 1 - 1 / (2 * np.arange(self.nr) + 1)
        modes = np.arange(1, self.nz + 1)
        self.axial_eigenvalues = 4 * np.sin(np.pi * modes / (2 * self.nz))**2
        k = np.pi * modes / length
        x = k * radius
        self.boundary_factor = length * k * (ive(1, x) / ive(0, x) + kve(1, x) / kve(0, x)) / 2

    def validate(self, rho):
        rho = np.asarray(rho, dtype=np.float64)
        if rho.shape != self.shape or not np.isfinite(rho).all():
            raise ValueError('Charge must be finite and match the [z,r] grid')
        return rho

    def charge(self, rho):
        return float(np.sum(self.validate(rho).sum(axis=0) * self.volumes))

    def _solve_modes(self, rhs):
        ab = np.zeros((3, self.nr))
        ab[0, 1:] = -self.upper[:-1]
        ab[2, :-1] = -self.lower[1:]
        for m, eigenvalue in enumerate(self.axial_eigenvalues):
            ab[1] = 2 + eigenvalue
            ab[1, -1] += self.upper[-1]  # homogeneous Dirichlet ghost
            rhs[m] = solve_banded((1, 1), ab, rhs[m], check_finite=False)
        return rhs

    def potential(self, rho):
        rhs = dst(self.validate(rho) * (self.dr**2 / EPS0), type=2, axis=0)
        uhat = self._solve_modes(rhs.copy())
        # u_ghost=-u_last, so grad_hat=-2*u_last/dr. Reproduce the
        # RODFT10/RODFT01 normalization and special last-mode factor upstream.
        am = uhat[:, -1] / self.boundary_factor
        boundary_hat = self.nz * am
        boundary_hat[-1] *= 3
        rhs[:, -1] += 2 * self.upper[-1] * boundary_hat
        u = idst(self._solve_modes(rhs), type=2, axis=0)
        boundary = idst(boundary_hat, type=2)
        return u, boundary

    def __call__(self, rho):
        u, boundary = self.potential(rho)
        er, ez = np.empty_like(u), np.empty_like(u)
        er[:, 1:-1] = (u[:, :-2] - u[:, 2:]) / (2 * self.dr)
        er[:, 0] = (u[:, 0] - u[:, 1]) / (2 * self.dr)
        er[:, -1] = (u[:, -2] + u[:, -1] - 2 * boundary) / (2 * self.dr)
        ez[1:-1] = (u[:-2] - u[2:]) / (2 * self.dz)
        ez[0] = (-u[0] - u[1]) / (2 * self.dz)
        ez[-1] = (u[-2] + u[-1]) / (2 * self.dz)
        return er, ez


def field_inner(a, b, volumes=None):
    """Mean Er*Er + Ez*Ez; optionally cylindrical volume weighted."""
    total = 0.
    for ac, bc in zip(a, b):
        for start in range(0, ac.shape[0], 128):
            block = ac[start:start+128] * bc[start:start+128]
            total += np.sum(block if volumes is None else block * volumes)
    denominator = a[0].size if volumes is None else a[0].shape[0] * np.sum(volumes)
    return float(total / denominator)


class FieldCorrector:
    """Minimize field MSE over a specified family of same-sign additions.

    Profiles: uniform, the previous variance-weighted correction (if supplied),
    and rectangular tiles (4 axial by 3 radial by default). All integrate to
    one coulomb using cylindrical volumes. The convex simplex optimization is
    global within this family, not over every possible cellwise correction.
    Increasing tiles enlarges the family but costs more Poisson solves.
    """
    def __init__(self, solver, tiles=(4, 3), volume_weighted=False,
                 progress=None):
        self.solver = solver
        self.metric_volumes = solver.volumes if volume_weighted else None
        self.variance = None
        self.names = []

        if len(tiles) != 2 or any(int(t) != t or not 1 <= t <= n for t,n in zip(tiles, solver.shape)):
            raise ValueError('Tiles must be positive integers no larger than grid dimensions')
        zb = np.linspace(0, solver.nz, int(tiles[0])+1, dtype=int)
        rb = np.linspace(0, solver.nr, int(tiles[1])+1, dtype=int)
        self.tiles = [(slice(zb[i],zb[i+1]), slice(rb[j],rb[j+1]))
                      for i in range(len(zb)-1) for j in range(len(rb)-1)]
        self.names += [f'tile_{i}' for i in range(len(self.tiles))]
        self.norms = []
        for i in range(len(self.names)):
            self.norms.append(solver.charge(self._raw_profile(i)))

        self.gram = np.empty((len(self.names), len(self.names)))
        with tempfile.TemporaryDirectory(prefix='field-correction-') as tmp:
            for i, name in enumerate(self.names):
                fields = solver(self.profile(i))
                path = Path(tmp) / f'{i}.npy'
                mapped = np.lib.format.open_memmap(path, mode='w+', dtype='float64',
                                                   shape=(2, *solver.shape))
                mapped[0], mapped[1] = fields
                mapped.flush()
                del mapped
                for j in range(i+1):
                    other = np.load(Path(tmp) / f'{j}.npy', mmap_mode='r')
                    self.gram[i,j] = self.gram[j,i] = field_inner(fields, other, self.metric_volumes)
                    del other
                del fields

    def _raw_profile(self, i):
        if self.names[i] == 'uniform':
            return np.ones(self.solver.shape)
        if self.names[i] == 'variance':
            # Old delta_rho proportional to variance * r, NOT variance * r^2.
            return self.variance * (np.arange(self.solver.nr) + .5)
        p = np.zeros(self.solver.shape)
        p[self.tiles[i - (2 if self.variance is not None else 1)]] = 1
        return p

    def profile(self, i):
        return self._raw_profile(i) / self.norms[i]

    def correct(self, prediction, target_rho):
        """Match Q(target_rho); reference_rho is never inferred from target_rho.

        Minimize ||E(corrected)-E(prediction)||^2
        """
        prediction = self.solver.validate(prediction)
        target = self.solver.charge(target_rho)
        delta = target - self.solver.charge(prediction)
        h = delta**2 * self.gram
        linear = np.zeros(len(self.names))
        baseline = 0.

        scale = max(float(np.max(np.abs(h))), float(np.max(np.abs(linear))), np.finfo(float).tiny)
        hs, ls = h / scale, linear / scale
        cost = lambda a: float(a @ hs @ a + 2 * ls @ a)
        vertices = np.eye(len(self.names))
        best = min(vertices, key=cost) 
        result = minimize(cost, best, jac=lambda a: 2*(hs @ a + ls),
            method='SLSQP', bounds=[(0,1)]*len(best),
            constraints=[dict(type='eq', fun=lambda a: a.sum()-1,
                              jac=lambda a: np.ones_like(a))],
            options=dict(ftol=1e-12, maxiter=2000))
        if not result.success:
            raise RuntimeError(f'Field correction optimization failed: {result.message}')
        weights = np.maximum(result.x, 0)
        weights /= weights.sum()
        if cost(weights) > cost(best):
            weights = best.copy()  # retain a feasible baseline on numerical ties
        direction = np.zeros(self.solver.shape)
        for i, weight in enumerate(weights):
            if weight > 0:
                direction += weight * self.profile(i)
        direction /= self.solver.charge(direction)
        corrected = prediction + delta * direction
        corrected += (target - self.solver.charge(corrected)) * direction
        return corrected
