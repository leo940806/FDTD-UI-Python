"""Memory-efficient Python translation of the active MATLAB FDTD simulation.

Install dependencies with ``python -m pip install -r requirements.txt`` and run
``python fdtd.py``. Use ``--steps 100 --no-plot`` for a short headless run.
To save and replay slices, for example:

    python fdtd.py -field Ez -plane xy -slices 30
    python fdtd.py --play fdtd_slices.npz

Plane and slice lists can be paired, e.g. ``-plane xy,xz,yz -slices 30,55,55``.
Indices are one-based field-array indices, including the PML. By default every
fifth time sample is saved. The full 3D field history is not retained.
During playback, edit each slice's vmin and vmax and press Enter or Apply.
Drag the time slider to inspect a recorded frame; this pauses playback.
Use Play/Pause to resume or stop the animation.
Runs use CPU threads for independent field updates on larger grids.
Sources add successive changes of a Gaussian to the split fields on every time
step; this differs from the original MATLAB hard source and is not a calibrated current.
New slice recordings include a red permittivity / blue conductivity overlay.
The wave is shown in grayscale to distinguish it from the material colors.
Use the Material opacity slider during playback to adjust its transparency.
Older recordings play without geometry and must be re-created to show it.
The inactive MATLAB point-charge source is not included.
Blue bitmap vias are reflected to match the other bitmap geometry; the original
MATLAB script assigns these vias without that reflection.
"""

from __future__ import annotations

import argparse
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


EPSILON0 = 8.85418782e-12
MU0 = 1.25663706e-6
C = 1.0 / math.sqrt(MU0 * EPSILON0)
COURANT = 0.8
BITMAP_DIR = Path(__file__).resolve().parent / "waveguide_PCB"
PARALLEL_MIN_CELLS = 300_000
SOURCE_MODEL = "soft-gaussian-difference-v2"


@dataclass(frozen=True)
class MaterialBlock:
    """Physical bounds in metres; upper bounds are exclusive."""
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]
    epsilon_r: float
    mu_r: float
    conductivity: float


@dataclass(frozen=True)
class MaterialCircle:
    """Circular XY cross-section extruded between z bounds, in metres."""
    center: tuple[float, float]
    radius: float
    z0: float
    z1: float
    epsilon_r: float
    mu_r: float
    conductivity: float

    @property
    def lower(self) -> tuple[float, float, float]:
        return (self.center[0] - self.radius, self.center[1] - self.radius, self.z0)

    @property
    def upper(self) -> tuple[float, float, float]:
        return (self.center[0] + self.radius, self.center[1] + self.radius, self.z1)


@dataclass(frozen=True)
class MaterialSplash:
    """Material assigned to a fixed set of physical grid-cell centres."""
    cells: tuple[tuple[float, float, float], ...]
    epsilon_r: float
    mu_r: float
    conductivity: float


def circle_mask(block: MaterialCircle, shape: tuple[int, int, int],
                spacing: tuple[float, float, float],
                x_slice: slice, y_slice: slice) -> np.ndarray:
    x = (np.arange(shape[0])[x_slice] + 0.5) * spacing[0] - block.center[0]
    y = (np.arange(shape[1])[y_slice] + 0.5) * spacing[1] - block.center[1]
    return np.hypot(x[:, None], y[None, :]) <= block.radius


@dataclass(frozen=True)
class Point:
    """Physical coordinates in metres and the field component."""
    position: tuple[float, float, float]
    component: str


def cell_index(value: float, count: int, spacing: float) -> int:
    """Return the containing physical-domain cell, tolerating roundoff at grid lines."""
    if not math.isfinite(value) or not 0 <= value < count * spacing:
        raise ValueError("Point coordinates must be finite and inside the physical domain.")
    coordinate = value / spacing
    nearest = round(coordinate)
    if math.isclose(coordinate, nearest, rel_tol=0.0, abs_tol=1e-10):
        coordinate = float(nearest)
    return min(int(coordinate), count - 1)


def plane_slice(array: np.ndarray, plane: str, index: int) -> np.ndarray:
    """Extract a plane at a one-based field-array index."""
    i = index - 1
    if plane == "xy":
        return array[:, :, i]
    if plane == "xz":
        return array[:, i, :]
    if plane == "yz":
        return array[i, :, :]
    raise ValueError("Plane must be xy, xz, or yz.")


class FDTD:
    """Split-field FDTD with consistently oriented bitmap geometry."""

    def __init__(
        self,
        substrate: np.ndarray | None,
        layout: np.ndarray | None,
        inner_shape: tuple[int, int, int] = (500, 500, 500),
        spacing: tuple[float, float, float] = (0.01, 0.01, 0.01),
        pml_fraction: float = 0.5,
        fr4_thickness: int = 6,
        *,
        blocks: tuple[MaterialBlock | MaterialCircle | MaterialSplash, ...] = (),
        sources: tuple[Point, ...] | None = None,
    ) -> None:
        self.nx_inner, self.ny_inner, self.nz_inner = inner_shape
        self.dx, self.dy, self.dz = spacing
        if min(inner_shape) < 1 or min(spacing) <= 0:
            raise ValueError("Grid dimensions and spacing must be positive.")
        if (substrate is None) != (layout is None):
            raise ValueError("Both PCB bitmaps must be supplied, or neither for an empty domain.")
        if substrate is not None and layout is not None:
            if substrate.shape[:2] != inner_shape[:2]:
                raise ValueError("Substrate bitmap must match the unpadded x-y grid.")
            if substrate.ndim not in (2, 3) or (substrate.ndim == 3 and substrate.shape[2] != 3):
                raise ValueError("Substrate bitmap must be grayscale or RGB.")
            if layout.shape != (*inner_shape[:2], 3):
                raise ValueError("LP1 bitmap must be RGB and match the unpadded x-y grid.")
        elif sources is None:
            raise ValueError("An empty domain requires explicit point sources.")

        self.dt = COURANT / (C * math.sqrt(sum(1.0 / d**2 for d in spacing)))
        self.pml = int(min(inner_shape) * pml_fraction / 2)
        if self.pml < 1:
            raise ValueError("PML thickness must be at least one grid cell.")
        p = self.pml
        self.nx, self.ny, self.nz = (n + 2 * p for n in inner_shape)
        nx, ny, nz = self.nx, self.ny, self.nz

        # MATLAB layer endpoints are one-based and inclusive.
        center = nz / 2
        bottom_first = math.trunc(center - fr4_thickness / 2 - 1)
        bottom_last = math.trunc(center - fr4_thickness / 2)
        fr4_first = math.trunc(center - fr4_thickness / 2 + 1)
        fr4_last = math.trunc(center + fr4_thickness / 2)
        top_first = math.trunc(center + fr4_thickness / 2 + 1)
        top_last = math.trunc(center + fr4_thickness / 2 + 2)
        if substrate is not None and (bottom_first < p + 1 or top_last > p + self.nz_inner):
            raise ValueError("PCB material layers must fit inside the unpadded z grid.")

        # Directional PML conductivity profiles.
        sigma_x = np.zeros((nx, ny, nz), dtype=np.float32)
        sigma_y = np.zeros_like(sigma_x)
        sigma_z = np.zeros_like(sigma_x)
        m, reflection = 3, 1e-16
        impedance = math.sqrt(MU0 / EPSILON0)
        maxima = [
            -(m + 1) * math.log(reflection) / (2 * impedance * p * d)
            for d in spacing
        ]
        for i in range(1, p + 1):
            profile = (i / p) ** m
            sigma_x[p - i, :, :] = sigma_x[nx - p + i - 1, :, :] = maxima[0] * profile
            sigma_y[:, p - i, :] = sigma_y[:, ny - p + i - 1, :] = maxima[1] * profile
            sigma_z[:, :, p - i] = sigma_z[:, :, nz - p + i - 1] = maxima[2] * profile

        # Material init; a MATLAB two-index read of RGB data uses its first channel.
        epsilon = np.full((nx, ny, nz), EPSILON0, dtype=np.float32)
        mu = np.full_like(epsilon, MU0)
        sigma_mat = np.zeros_like(epsilon)
        inner = (slice(p, p + self.nx_inner), slice(p, p + self.ny_inner))
        sigma_fr4 = 2 * math.pi * 3.5e9 * 4.2 * EPSILON0 * 0.02

        def assign(mask: np.ndarray, first: int, last: int, er: float, mur: float, sigma: float) -> None:
            region = (*inner, slice(first - 1, last))
            epsilon[region][mask] = er * EPSILON0
            mu[region][mask] = mur * MU0
            sigma_mat[region][mask] = sigma

        if substrate is not None and layout is not None:
            substrate_channel = substrate if substrate.ndim == 2 else substrate[:, :, 0]
            substrate_mask = np.flip(substrate_channel == 0, axis=(0, 1))
            top_mask = np.flip(layout[:, :, 0] == 0, axis=(0, 1))
            blue_mask = np.flip(
                (layout[:, :, 0] < 50) & (layout[:, :, 1] < 50) & (layout[:, :, 2] > 200),
                axis=(0, 1),
            )
            assign(substrate_mask, fr4_first, fr4_last, 4.2, 1.0, sigma_fr4)
            assign(substrate_mask, bottom_first, bottom_last, 1.0, 0.999994, 5.8001e7)
            assign(top_mask, top_first, top_last, 1.0, 0.999994, 5.8001e7)
            assign(blue_mask, bottom_first, top_last, 1.0, 0.999994, 5.8001e7)

            red_mask = (layout[:, :, 0] > 200) & (layout[:, :, 1] < 50) & (layout[:, :, 2] < 50)
            red_x, red_y = np.nonzero(red_mask)
            if sources is None and red_x.size == 0:
                raise ValueError("LP1 bitmap does not contain a red source pixel.")
            self.source_x = p + self.nx_inner - red_x - 1
            self.source_y = p + self.ny_inner - red_y - 1
        else:
            self.source_x = np.array([], dtype=int)
            self.source_y = np.array([], dtype=int)
        self.point_sources = None if sources is None else []
        self._executor: ThreadPoolExecutor | None = None
        self._parallel_workers = 1
        if self.point_sources is not None:
            for source in sources:
                component, index = self.point_index(source)
                if (component, index) in self.point_sources:
                    raise ValueError("Two sources cannot occupy the same field component and cell.")
                self.point_sources.append((component, index))
        for block in blocks:
            if isinstance(block, MaterialSplash):
                if not block.cells:
                    raise ValueError("Splash must contain at least one grid cell.")
                values = (block.epsilon_r, block.mu_r, block.conductivity)
                if not all(math.isfinite(v) for v in values):
                    raise ValueError("Splash material properties must be finite.")
                if (block.epsilon_r <= 0 or block.mu_r <= 0
                        or block.epsilon_r * block.mu_r < COURANT**2):
                    raise ValueError("Splash requires positive epsilon_r and mu_r with epsilon_r * mu_r >= 0.64 for the current CFL timestep.")
                if block.conductivity < 0:
                    raise ValueError("Splash conductivity cannot be negative.")
                indices = []
                for position in block.cells:
                    if len(position) != 3:
                        raise ValueError("Each splash cell must have three coordinates.")
                    indices.append(tuple(
                        p + cell_index(value, n, d)
                        for value, n, d in zip(position, inner_shape, spacing)
                    ))
                if len(set(indices)) != len(indices):
                    raise ValueError("Splash cells must map to distinct grid cells.")
                x_indices, y_indices, z_indices = zip(*indices)
                with np.errstate(over="raise", invalid="raise"):
                    epsilon[x_indices, y_indices, z_indices] = block.epsilon_r * EPSILON0
                    mu[x_indices, y_indices, z_indices] = block.mu_r * MU0
                    sigma_mat[x_indices, y_indices, z_indices] = block.conductivity
                if (np.any(epsilon[x_indices, y_indices, z_indices] <= 0)
                        or np.any(mu[x_indices, y_indices, z_indices] <= 0)):
                    raise ValueError("Splash material properties are too small for the solver's float32 precision.")
                continue
            if isinstance(block, MaterialCircle):
                if (len(block.center) != 2 or not math.isfinite(block.radius)
                        or block.radius <= 0):
                    raise ValueError("Circle requires a finite positive radius and two center coordinates.")
            if len(block.lower) != 3 or len(block.upper) != 3:
                raise ValueError("Block bounds must have three coordinates.")
            values = (*block.lower, *block.upper, block.epsilon_r, block.mu_r, block.conductivity)
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Block bounds and material properties must be finite.")
            if (block.epsilon_r <= 0 or block.mu_r <= 0
                    or block.epsilon_r * block.mu_r < COURANT**2):
                raise ValueError("Block requires positive epsilon_r and mu_r with epsilon_r * mu_r >= 0.64 for the current CFL timestep.")
            if block.conductivity < 0:
                raise ValueError("Block conductivity cannot be negative.")
            slices = []
            for axis, (lower, upper, n, d) in enumerate(zip(block.lower, block.upper, inner_shape, spacing)):
                if not 0 <= lower < upper <= n * d:
                    raise ValueError("Block bounds must lie inside the physical domain.")
                centers = (np.arange(n) + 0.5) * d
                within_upper = centers <= upper if isinstance(block, MaterialCircle) and axis < 2 else centers < upper
                cells = np.flatnonzero((centers >= lower) & within_upper)
                if not cells.size:
                    raise ValueError("Block must contain at least one cell center in each dimension.")
                slices.append(slice(p + int(cells[0]), p + int(cells[-1]) + 1))
            region = tuple(slices)
            mask = None
            if isinstance(block, MaterialCircle):
                mask = circle_mask(block, inner_shape, spacing,
                                   slice(slices[0].start - p, slices[0].stop - p),
                                   slice(slices[1].start - p, slices[1].stop - p))
                if not np.any(mask):
                    raise ValueError("Circle must contain at least one XY cell center.")
            with np.errstate(over="raise", invalid="raise"):
                if mask is None:
                    epsilon[region] = block.epsilon_r * EPSILON0
                    mu[region] = block.mu_r * MU0
                    sigma_mat[region] = block.conductivity
                else:
                    epsilon[region][mask] = block.epsilon_r * EPSILON0
                    mu[region][mask] = block.mu_r * MU0
                    sigma_mat[region][mask] = block.conductivity
            assigned_epsilon = epsilon[region] if mask is None else epsilon[region][mask]
            assigned_mu = mu[region] if mask is None else mu[region][mask]
            if np.any(assigned_epsilon <= 0) or np.any(assigned_mu <= 0):
                raise ValueError("Block material properties are too small for the solver's float32 precision.")
        self.source_z = top_last - 1
        self.time_index = 1
        self.probe = (p + int(0.4 * self.nx_inner) - 1,
                      p + int(0.8 * self.ny_inner) - 1,
                      math.trunc(nz / 2) - 1)

        # Match magnetic PML damping to the local electric PML damping.
        self.material = (epsilon, mu, sigma_mat)
        self.pml_sigma = (sigma_x, sigma_y, sigma_z)
        self.e_coeff = []
        self.h_coeff = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for sigma_pml in self.pml_sigma:
                electric_loss = (sigma_mat + sigma_pml) * self.dt / (2 * epsilon)
                magnetic_sigma = sigma_pml * mu / epsilon
                magnetic_loss = magnetic_sigma * self.dt / (2 * mu)
                self.e_coeff.append(((1 - electric_loss) / (1 + electric_loss),
                                     (self.dt / epsilon) / (1 + electric_loss)))
                self.h_coeff.append(((1 - magnetic_loss) / (1 + magnetic_loss),
                                     (self.dt / mu) / (1 + magnetic_loss)))

        # Field init: retain the latest time level rather than all nt time levels.
        ex_shape, ey_shape, ez_shape = (nx, ny + 1, nz + 1), (nx + 1, ny, nz + 1), (nx + 1, ny + 1, nz)
        self.ex, self.exy, self.exz = (np.zeros(ex_shape, dtype=np.float32) for _ in range(3))
        self.ey, self.eyx, self.eyz = (np.zeros(ey_shape, dtype=np.float32) for _ in range(3))
        self.ez, self.ezx, self.ezy = (np.zeros(ez_shape, dtype=np.float32) for _ in range(3))
        self.hx, self.hxy, self.hxz = (np.zeros(ex_shape, dtype=np.float32) for _ in range(3))
        self.hy, self.hyx, self.hyz = (np.zeros(ey_shape, dtype=np.float32) for _ in range(3))
        self.hz, self.hzx, self.hzy = (np.zeros(ez_shape, dtype=np.float32) for _ in range(3))

    def point_index(self, point: Point) -> tuple[str, tuple[int, int, int]]:
        """Map physical coordinates to the containing unpadded grid cell."""
        component = point.component.lower()
        if component not in ("ex", "ey", "ez", "hx", "hy", "hz"):
            raise ValueError("Point component must be Ex, Ey, Ez, Hx, Hy, or Hz.")
        if len(point.position) != 3:
            raise ValueError("Point coordinates must have three values.")
        indices = []
        for value, n, spacing in zip(point.position, (self.nx_inner, self.ny_inner, self.nz_inner),
                                      (self.dx, self.dy, self.dz)):
            indices.append(self.pml + cell_index(value, n, spacing))
        return component, (indices[0], indices[1], indices[2])

    @contextmanager
    def parallel_updates(self, max_workers: int = 3):
        """Parallelize independent components during a run on sufficiently large grids."""
        if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
            raise ValueError("The maximum worker count must be a positive integer.")
        if self._executor is not None:
            raise RuntimeError("Parallel updates are already active for this simulation.")
        workers = min(max_workers, os.cpu_count() or 1)
        if self.nx * self.ny * self.nz < PARALLEL_MIN_CELLS or workers < 2:
            yield
            return
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fdtd") as executor:
            self._executor = executor
            self._parallel_workers = workers
            try:
                yield
            finally:
                self._executor = None
                self._parallel_workers = 1

    @staticmethod
    def _thread_update(update, error_settings, *bounds) -> None:
        with np.errstate(**error_settings):
            update(*bounds)

    def _update_phase(self, updates) -> None:
        if self._executor is None:
            for update in updates:
                update()
        else:
            settings = np.geterr()
            chunks = min(self.nx, (self._parallel_workers + 2) // 3)
            if chunks == 1:
                futures = [self._executor.submit(self._thread_update, update, settings) for update in updates]
            else:
                futures = [
                    self._executor.submit(self._thread_update, update, settings,
                                          i * self.nx // chunks, (i + 1) * self.nx // chunks)
                    for update in updates for i in range(chunks)
                ]
            wait(futures)
            for future in futures:
                future.result()

    def _update_ex(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        end = nx if end is None else end
        dy, dz = self.dy, self.dz
        (_, _), (aye, bye), (aze, bze) = self.e_coeff
        ex, exy, exz = self.ex, self.exy, self.exz
        hy, hz = self.hy, self.hz
        s = np.s_[start:end, 1:ny, 1:nz]
        exy[s] = aye[s] * exy[s] + bye[s] * (hz[s] - hz[start:end, :ny-1, 1:nz]) / dy
        exz[s] = aze[s] * exz[s] - bze[s] * (hy[s] - hy[start:end, 1:ny, :nz-1]) / dz
        ex[s] = exy[s] + exz[s]

    def _update_ey(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        start, end = max(1, start), nx if end is None else end
        dx, dz = self.dx, self.dz
        (axe, bxe), (_, _), (aze, bze) = self.e_coeff
        ey, eyx, eyz = self.ey, self.eyx, self.eyz
        hx, hz = self.hx, self.hz
        s = np.s_[start:end, :ny, 1:nz]
        eyx[s] = axe[s] * eyx[s] - bxe[s] * (hz[s] - hz[start-1:end-1, :ny, 1:nz]) / dx
        eyz[s] = aze[s] * eyz[s] + bze[s] * (hx[s] - hx[start:end, :ny, :nz-1]) / dz
        ey[s] = eyx[s] + eyz[s]

    def _update_ez(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        start, end = max(1, start), nx if end is None else end
        dx, dy = self.dx, self.dy
        (axe, bxe), (aye, bye), (_, _) = self.e_coeff
        ez, ezx, ezy = self.ez, self.ezx, self.ezy
        hx, hy = self.hx, self.hy
        s = np.s_[start:end, 1:ny, :nz]
        ezx[s] = axe[s] * ezx[s] + bxe[s] * (hy[s] - hy[start-1:end-1, 1:ny, :nz]) / dx
        ezy[s] = aye[s] * ezy[s] - bye[s] * (hx[s] - hx[start:end, :ny-1, :nz]) / dy
        ez[s] = ezx[s] + ezy[s]

    def _update_hx(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        start, end = max(1, start), nx if end is None else end
        dy, dz = self.dy, self.dz
        (_, _), (ayh, byh), (azh, bzh) = self.h_coeff
        hx, hxy, hxz = self.hx, self.hxy, self.hxz
        ey, ez = self.ey, self.ez
        s = np.s_[start:end, :ny, :nz]
        hxy[s] = ayh[s] * hxy[s] - byh[s] * (ez[start:end, 1:ny+1, :nz] - ez[s]) / dy
        hxz[s] = azh[s] * hxz[s] + bzh[s] * (ey[start:end, :ny, 1:nz+1] - ey[s]) / dz
        hx[s] = hxy[s] + hxz[s]

    def _update_hy(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        end = nx if end is None else end
        dx, dz = self.dx, self.dz
        (axh, bxh), (_, _), (azh, bzh) = self.h_coeff
        hy, hyx, hyz = self.hy, self.hyx, self.hyz
        ex, ez = self.ex, self.ez
        s = np.s_[start:end, 1:ny, :nz]
        hyx[s] = axh[s] * hyx[s] + bxh[s] * (ez[start+1:end+1, 1:ny, :nz] - ez[s]) / dx
        hyz[s] = azh[s] * hyz[s] - bzh[s] * (ex[start:end, 1:ny, 1:nz+1] - ex[s]) / dz
        hy[s] = hyx[s] + hyz[s]

    def _update_hz(self, start: int = 0, end: int | None = None) -> None:
        nx, ny, nz = self.nx, self.ny, self.nz
        end = nx if end is None else end
        dx, dy = self.dx, self.dy
        (axh, bxh), (ayh, byh), (_, _) = self.h_coeff
        hz, hzx, hzy = self.hz, self.hzx, self.hzy
        ex, ey = self.ex, self.ey
        s = np.s_[start:end, :ny, 1:nz]
        hzx[s] = axh[s] * hzx[s] - bxh[s] * (ey[start+1:end+1, :ny, 1:nz] - ey[s]) / dx
        hzy[s] = ayh[s] * hzy[s] + byh[s] * (ex[start:end, 1:ny+1, 1:nz] - ex[s]) / dy
        hz[s] = hzx[s] + hzy[s]

    def step(self, t: int) -> None:
        """Advance one step; t is the original MATLAB one-based time index."""
        if t != self.time_index + 1:
            raise ValueError(f"Expected time index {self.time_index + 1}, got {t}.")
        self._update_phase((self._update_ex, self._update_ey, self._update_ez))

        amplitude = 10 * math.exp(-0.5 * ((t - 50) / (50 / 2.35482)) ** 2)
        if t > 2:
            amplitude -= 10 * math.exp(-0.5 * ((t - 1 - 50) / (50 / 2.35482)) ** 2)
        if self.point_sources is None:
            index = np.ix_(np.unique(self.source_x), np.unique(self.source_y), [self.source_z])
            self.exy[index] += amplitude / 2
            self.exz[index] += amplitude / 2
            self.ex[index] = self.exy[index] + self.exz[index]
        else:
            for component, index in self.point_sources:
                if component.startswith("e"):
                    self._inject_soft_source(component, index, amplitude)

        self._update_phase((self._update_hx, self._update_hy, self._update_hz))
        if self.point_sources is not None:
            for component, index in self.point_sources:
                if component.startswith("h"):
                    self._inject_soft_source(component, index, amplitude)
        self.time_index = t

    def _inject_soft_source(self, component: str, index: tuple[int, int, int], amplitude: float) -> None:
        split_names = {
            "ex": ("exy", "exz"), "ey": ("eyx", "eyz"), "ez": ("ezx", "ezy"),
            "hx": ("hxy", "hxz"), "hy": ("hyx", "hyz"), "hz": ("hzx", "hzy"),
        }
        first, second = (getattr(self, name) for name in split_names[component])
        first[index] += amplitude / 2
        second[index] += amplitude / 2
        getattr(self, component)[index] = first[index] + second[index]

    def run(self, nt: int, progress: bool = True, recorder: SliceRecorder | None = None) -> np.ndarray:
        """Run from the initial state, returning the MATLAB-style Ez probe history."""
        if nt < 3:
            raise ValueError("The number of time samples must be at least 3.")
        if self.time_index != 1:
            raise ValueError("Create a new FDTD instance to start a new run.")
        if recorder is not None and recorder.simulation is not self:
            raise ValueError("The slice recorder belongs to a different simulation.")
        history = np.zeros(nt, dtype=np.float32)
        if recorder is not None:
            recorder.capture(1)
        with self.parallel_updates(), np.errstate(over="raise", invalid="raise", divide="raise"):
            for t in range(2, nt):
                self.step(t)
                history[t - 1] = self.ez[self.probe]
                if recorder is not None and (t - 1) % recorder.interval == 0:
                    recorder.capture(t)
                if progress and (t % max(1, nt // 10) == 0 or t == nt - 1):
                    print(f"Step {t - 1}/{nt - 2}", flush=True)
        return history


class SliceRecorder:
    """Capture selected one-based planes without retaining 3D field history."""

    def __init__(
        self,
        simulation: FDTD,
        field: str,
        planes: list[str],
        indices: list[int],
        interval: int = 5,
    ) -> None:
        field = field.lower()
        if field not in ("ex", "ey", "ez", "hx", "hy", "hz"):
            raise ValueError("Field must be Ex, Ey, Ez, Hx, Hy, or Hz.")
        if interval < 1:
            raise ValueError("Slice interval must be at least 1.")
        if not planes or len(planes) != len(indices):
            raise ValueError("Each requested plane must have one slice index.")
        self.simulation = simulation
        self.field = field
        self.planes = [plane.lower() for plane in planes]
        self.indices = indices
        self.interval = interval
        self.times: list[int] = []
        self.frames: list[list[np.ndarray]] = [[] for _ in planes]
        shape = getattr(simulation, field).shape
        for plane, index in zip(self.planes, indices):
            if plane not in ("xy", "xz", "yz"):
                raise ValueError("Plane must be xy, xz, or yz.")
            axis = {"xy": 2, "xz": 1, "yz": 0}[plane]
            if not 1 <= index <= shape[axis]:
                raise ValueError(
                    f"{field.upper()} {plane} slice index must be between 1 and {shape[axis]}."
                )

    def capture(self, t: int) -> None:
        if t != self.simulation.time_index:
            raise ValueError("Slice time index must match the current simulation state.")
        field = getattr(self.simulation, self.field)
        for plane, index, frames in zip(self.planes, self.indices, self.frames):
            frames.append(plane_slice(field, plane, index).copy())
        self.times.append(t)

    def archive_data(self) -> dict[str, np.ndarray]:
        if not self.times:
            raise ValueError("No slice frames have been captured.")
        data = {
            "field": np.array(self.field),
            "planes": np.array(self.planes),
            "indices": np.array(self.indices),
            "samples": np.array(self.times),
            "dt": np.array(self.simulation.dt),
            "spacing": np.array((self.simulation.dx, self.simulation.dy, self.simulation.dz)),
        }
        data.update({f"slice_{i}": np.stack(frames) for i, frames in enumerate(self.frames)})
        epsilon, _, conductivity = self.simulation.material
        field_shape = getattr(self.simulation, self.field).shape
        padding = tuple((0, field_size - size) for field_size, size in zip(field_shape, epsilon.shape))
        # Staggered field arrays have extra boundary samples with no material cell.
        relative_epsilon = np.pad(epsilon / EPSILON0, padding, constant_values=1.0)
        padded_conductivity = np.pad(conductivity, padding, constant_values=0.0)
        data["max_epsilon_r"] = np.array(np.max(relative_epsilon))
        data["max_conductivity"] = np.array(np.max(conductivity))
        for i, (plane, index) in enumerate(zip(self.planes, self.indices)):
            data[f"epsilon_r_{i}"] = plane_slice(relative_epsilon, plane, index).copy()
            data[f"conductivity_{i}"] = plane_slice(padded_conductivity, plane, index).copy()
        return data

    def save(self, path: Path) -> None:
        data = self.archive_data()
        with path.open("xb") as output:
            np.savez_compressed(output, **data)


def material_overlay(epsilon_r: np.ndarray, conductivity: np.ndarray,
                     max_epsilon_r: float, max_conductivity: float) -> np.ndarray:
    """Map permittivity to red and logarithmic physical conductivity to blue."""
    red = np.zeros_like(epsilon_r, dtype=np.float32)
    blue = np.zeros_like(conductivity, dtype=np.float32)
    if max_epsilon_r > 1:
        red = np.clip((epsilon_r - 1) / (max_epsilon_r - 1), 0, 1)
    if max_conductivity > 0:
        blue = np.clip(np.log1p(conductivity) / math.log1p(max_conductivity), 0, 1)
    total = red + blue
    rgba = np.zeros((*epsilon_r.shape, 4), dtype=np.float32)
    np.divide(red, total, out=rgba[:, :, 0], where=total > 0)
    np.divide(blue, total, out=rgba[:, :, 2], where=total > 0)
    rgba[:, :, 3] = np.maximum(red, blue)
    return rgba


def play_slices(path: Path) -> None:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    show_slice_data(data)


def show_slice_data(data: dict[str, np.ndarray], *, block: bool = True,
                    autoplay: bool = True) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.widgets import Button, Slider, TextBox

    field = str(data["field"])
    planes = data["planes"]
    indices = data["indices"]
    samples = data["samples"]
    dt = float(data["dt"])
    frames = [data[f"slice_{i}"] for i in range(len(planes))]
    material_keys = {"max_epsilon_r", "max_conductivity"}
    material_keys.update(f"epsilon_r_{i}" for i in range(len(planes)))
    material_keys.update(f"conductivity_{i}" for i in range(len(planes)))
    available_keys = material_keys.intersection(data)
    if not available_keys:
        warnings.warn("This recording has no material data; rerun the simulation to display geometry.",
                      UserWarning, stacklevel=2)
        materials = None
    elif available_keys != material_keys:
        raise ValueError("Slice archive has incomplete material data.")
    else:
        max_epsilon_r = float(data["max_epsilon_r"])
        max_conductivity = float(data["max_conductivity"])
        materials = [(data[f"epsilon_r_{i}"], data[f"conductivity_{i}"])
                     for i in range(len(planes))]
    if not frames or len(samples) == 0 or len(indices) != len(planes):
        raise ValueError("Slice archive has missing planes, indices, or samples.")
    if any(frame.ndim != 3 or frame.shape[0] != len(samples) for frame in frames):
        raise ValueError("Slice archive frames do not match its sample indices.")
    if materials is not None:
        if (not math.isfinite(max_epsilon_r) or max_epsilon_r <= 0
                or not math.isfinite(max_conductivity) or max_conductivity < 0):
            raise ValueError("Slice archive has invalid material normalization values.")
        for frame, (epsilon_r, conductivity) in zip(frames, materials):
            if (epsilon_r.shape != frame.shape[1:] or conductivity.shape != frame.shape[1:]
                    or not np.all(np.isfinite(epsilon_r)) or np.any(epsilon_r <= 0)
                    or not np.all(np.isfinite(conductivity)) or np.any(conductivity < 0)):
                raise ValueError("Slice archive has invalid material slices.")

    fig, axes = plt.subplots(1, len(frames), squeeze=False, figsize=(6 * len(frames), 6))
    images = []
    overlays = []
    for i, (ax, plane, index, frame) in enumerate(zip(axes[0], planes, indices, frames)):
        limit = float(np.max(np.abs(frame))) or 1.0
        width, height = frame.shape[1:]
        extent = (0.5, width + 0.5, 0.5, height + 0.5)
        image = ax.imshow(frame[0].T, origin="lower", cmap="gray" if materials is not None else "RdBu_r",
                          vmin=-limit, vmax=limit,
                          extent=extent, aspect="equal")
        if materials is not None:
            epsilon_r, conductivity = materials[i]
            rgba = material_overlay(epsilon_r, conductivity, max_epsilon_r, max_conductivity)
            overlays.append(ax.imshow(rgba.transpose(1, 0, 2), origin="lower", extent=extent,
                                      interpolation="nearest", alpha=0.45, aspect="equal"))
        ax.set_title(f"{field.upper()} {plane} slice {index}")
        ax.set_xlabel(f"{plane[0]} index")
        ax.set_ylabel(f"{plane[1]} index")
        fig.colorbar(image, ax=ax)
        images.append(image)

    time_offset = 0.5 if field.lower().startswith("h") else 0.0

    def time_ns(frame_index: int) -> float:
        return (float(samples[frame_index]) + time_offset) * dt * 1e9

    title = fig.suptitle(f"Sample {samples[0]}  (t = {time_ns(0):.4g} ns)")
    if materials is not None:
        fig.text(0.5, 0.94, "Material: red = relative permittivity, blue = conductivity (log scale)",
                 ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.36, 1, 0.86 if materials is not None else 0.95))
    if materials is not None:
        opacity_slider = Slider(fig.add_axes([0.38, 0.89, 0.28, 0.025]),
                                "Material opacity", 0.0, 1.0, valinit=0.45)

        def set_opacity(value):
            for overlay in overlays:
                overlay.set_alpha(value)
            fig.canvas.draw_idle()

        opacity_slider.on_changed(set_opacity)
        setattr(fig, "_fdtd_opacity_slider", opacity_slider)

    def add_controls(ax, image):
        pos = ax.get_position()
        left, width = pos.x0 + pos.width * 0.23, pos.width * 0.77
        vmin_box = TextBox(fig.add_axes([left, 0.20, width, 0.045]), "vmin ", initial=repr(image.get_clim()[0]))
        vmax_box = TextBox(fig.add_axes([left, 0.14, width, 0.045]), "vmax ", initial=repr(image.get_clim()[1]))
        button = Button(fig.add_axes([left, 0.075, width, 0.045]), "Apply")
        status = fig.text(pos.x0, 0.035, "", color="red", fontsize=9)

        def apply_limits(_):
            try:
                vmin, vmax = float(vmin_box.text), float(vmax_box.text)
            except ValueError:
                status.set_text("Enter numeric vmin and vmax.")
            else:
                if not math.isfinite(vmin) or not math.isfinite(vmax):
                    status.set_text("Limits must be finite.")
                elif vmin >= vmax:
                    status.set_text("vmin must be less than vmax.")
                else:
                    image.set_clim(vmin, vmax)
                    status.set_text("")
            fig.canvas.draw_idle()

        vmin_box.on_submit(apply_limits)
        vmax_box.on_submit(apply_limits)
        button.on_clicked(apply_limits)
        return vmin_box, vmax_box, button, status

    controls = [add_controls(ax, image) for ax, image in zip(axes[0], images)]
    setattr(fig, "_fdtd_color_controls", controls)

    time_slider = Slider(fig.add_axes([0.24, 0.29, 0.65, 0.03]), "Time",
                         0, max(1, len(samples) - 1), valinit=0, valstep=1)
    playing = autoplay and len(samples) > 1
    play_button = Button(fig.add_axes([0.06, 0.28, 0.10, 0.05]),
                         "Pause" if playing else "Play")
    if len(samples) == 1:
        time_slider.set_active(False)
        play_button.set_active(False)
    state = {"next": 1 % len(samples), "playing": playing}

    def set_frame(frame_index: int) -> None:
        for image, frame in zip(images, frames):
            image.set_data(frame[frame_index].T)
        title.set_text(f"Sample {samples[frame_index]}  (t = {time_ns(frame_index):.4g} ns)")
        time_slider.valtext.set_text(f"{time_ns(frame_index):.4g} ns")

    def frame_indices():
        while True:
            frame_index = state["next"]
            state["next"] = (frame_index + 1) % len(samples)
            yield frame_index

    def update(frame_index: int):
        time_slider.eventson = False
        time_slider.drawon = False
        time_slider.set_val(frame_index)
        time_slider.eventson = True
        time_slider.drawon = True
        set_frame(frame_index)
        return images

    animation = FuncAnimation(fig, update, frames=frame_indices, init_func=lambda: images,
                              interval=500, cache_frame_data=False)

    def seek(value):
        frame_index = int(value)
        animation.pause()
        state["playing"] = False
        state["next"] = (frame_index + 1) % len(samples)
        play_button.label.set_text("Play")
        set_frame(frame_index)
        fig.canvas.draw_idle()

    def toggle_play(_):
        if state["playing"]:
            animation.pause()
            play_button.label.set_text("Play")
        else:
            animation.resume()
            play_button.label.set_text("Pause")
        state["playing"] = not state["playing"]
        fig.canvas.draw_idle()

    time_slider.on_changed(seek)
    play_button.on_clicked(toggle_play)
    set_frame(0)
    setattr(fig, "_fdtd_animation", animation)
    setattr(fig, "_fdtd_time_slider", time_slider)
    setattr(fig, "_fdtd_play_button", play_button)
    if not playing:
        fig.canvas.draw()
        animation.pause()
    if block:
        plt.show()
    else:
        plt.show(block=False)


def read_bitmap(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image).copy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, help="Override the number of time samples.")
    parser.add_argument("--no-plot", action="store_true", help="Run without opening a plot.")
    parser.add_argument("-field", "--field", help="Field component: Ex, Ey, Ez, Hx, Hy, or Hz (default: Ez).")
    parser.add_argument("-plane", "--plane", help="Comma-separated planes: xy, xz, or yz.")
    parser.add_argument("-slices", "--slices", help="Comma-separated one-based slice indices, including PML.")
    parser.add_argument("--interval", type=int, help="Capture every N time samples (default: 5).")
    parser.add_argument("--save-slices", type=Path, help="Output NPZ path (default: fdtd_slices.npz).")
    parser.add_argument("--play", type=Path, help="Play an existing slice archive without running the solver.")
    args = parser.parse_args()
    if args.play:
        if (args.plane is not None or args.slices is not None or args.save_slices is not None
                or args.steps is not None or args.no_plot or args.field is not None or args.interval is not None):
            parser.error("--play cannot be combined with simulation or slice selection options.")
        play_slices(args.play)
        return
    if (args.plane is None) != (args.slices is None):
        parser.error("-plane and -slices must be provided together.")
    if args.save_slices is not None and args.plane is None:
        parser.error("--save-slices requires -plane and -slices.")
    if args.plane is None and (args.field is not None or args.interval is not None):
        parser.error("-field and --interval require -plane and -slices.")
    planes = []
    indices = []
    output = None
    if args.plane is not None:
        planes = [value.strip().lower() for value in args.plane.split(",")]
        try:
            indices = [int(value.strip()) for value in args.slices.split(",")]
        except ValueError:
            parser.error("-slices must contain comma-separated integer indices.")
        if len(planes) == 1:
            planes *= len(indices)
        output = args.save_slices or Path("fdtd_slices.npz")
        if output.exists():
            parser.error(f"Slice output already exists: {output}. Choose a new --save-slices path.")
    start = time.perf_counter()
    simulation = FDTD(read_bitmap(BITMAP_DIR / "substrate_100x100.bmp"),
                      read_bitmap(BITMAP_DIR / "LP1_100x100.bmp"))
    recorder = None
    if output is not None:
        try:
            recorder = SliceRecorder(simulation, args.field or "Ez", planes, indices,
                                     args.interval if args.interval is not None else 5)
        except ValueError as exc:
            parser.error(str(exc))
    nt = args.steps if args.steps is not None else int(2e-8 / simulation.dt)
    history = simulation.run(nt, recorder=recorder)
    print(f"Completed in {time.perf_counter() - start:.2f} s; peak probe |Ez| = {np.max(np.abs(history)):.6g}")
    if recorder is not None and output is not None:
        recorder.save(output)
        print(f"Saved {len(recorder.times)} slice frames to {output}")
    if not args.no_plot:
        import matplotlib.pyplot as plt

        if output is not None:
            play_slices(output)
        plt.plot(np.arange(1, nt + 1), history)
        plt.xlabel("Time sample")
        plt.ylabel("Ez")
        plt.show()


if __name__ == "__main__":
    main()
