"""Line-scan helpers for the point-source FDTD editor."""

import math
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from contextlib import nullcontext

import numpy as np

from fdtd import MaterialBlock, MaterialCircle, MaterialSplash, Point, cell_index


def scan_points(anchor: Point, axis: str, start: float, end: float, resolution: float,
                shape: tuple[int, int, int], spacing: tuple[float, float, float]) -> tuple[Point, ...]:
    if axis not in ("X", "Y", "Z"):
        raise ValueError("Choose X, Y, or Z as the scan direction.")
    if (not all(math.isfinite(v) for v in (start, end, resolution))
            or resolution <= 0 or start == end):
        raise ValueError("Scan start and end must differ and resolution must be finite and positive.")
    a = "XYZ".index(axis)
    if not 0 <= start < shape[a] * spacing[a] or not 0 <= end < shape[a] * spacing[a]:
        raise ValueError("Scan start and end must be inside the physical domain.")
    if len(anchor.position) != 3:
        raise ValueError("Antenna position needs three coordinates.")
    for value, n, d in zip(anchor.position, shape, spacing):
        cell_index(value, n, d)
    if anchor.component not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        raise ValueError("Choose a valid antenna field component.")
    ratio = abs(end - start) / resolution
    if not math.isfinite(ratio) or ratio >= shape[a]:
        raise ValueError("Scan has too many positions for the grid; increase the resolution.")
    count = math.floor(ratio + 1e-10) + 1
    if count < 2:
        raise ValueError("The scan must contain at least two positions.")
    direction = 1 if end > start else -1
    points = []
    cells = set()
    for i in range(count):
        position = list(anchor.position)
        position[a] = start + direction * i * resolution
        index = cell_index(position[a], shape[a], spacing[a])
        if index in cells:
            raise ValueError("Scan positions map to the same grid cell; increase the resolution.")
        cells.add(index)
        points.append(Point(tuple(position), anchor.component))
    return tuple(points)


def run_scan(simulate, mode: str, materials: tuple[MaterialBlock | MaterialCircle | MaterialSplash, ...],
             targets: tuple[int, ...], points: tuple[Point, ...], nt: int,
             cancel: threading.Event, report, grid, trace_report=None, *,
             parallel: bool = False) -> tuple[np.ndarray, np.ndarray]:
    if not points or not targets or len(set(targets)) != len(targets):
        raise ValueError("Choose scan positions and one or more distinct target materials.")
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= len(materials) for i in targets):
        raise ValueError("Invalid target material selection.")
    target_set = set(targets)
    background = tuple(obj for i, obj in enumerate(materials) if i not in target_set)
    differences = []
    times = np.empty(0, dtype=np.float64)
    report_lock = threading.Lock()
    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gpr") if parallel else nullcontext()
    with pool as executor:
        for i, point in enumerate(points):
            def run_phase(phase, blocks):
                if cancel.is_set():
                    raise InterruptedError("GPR scan cancelled.")

                def progress(done, total):
                    with report_lock:
                        report(i + 1, len(points), phase, done, total)

                return simulate(mode, blocks, (point,), (point,), nt, cancel, progress, grid=grid)

            if executor is None:
                reference_result = run_phase("Reference", background)
                target_result = run_phase("Target", materials)
            else:
                futures = (executor.submit(run_phase, "Reference", background),
                           executor.submit(run_phase, "Target", materials))
                wait(futures, return_when=FIRST_EXCEPTION)
                for future in futures:
                    if future.done() and future.exception() is not None:
                        cancel.set()
                        future.result()
                reference_result, target_result = (future.result() for future in futures)
            if cancel.is_set():
                raise InterruptedError("GPR scan cancelled.")
            times, reference, _ = reference_result
            current_times, signals, _ = target_result
            if not np.array_equal(times, current_times):
                raise ValueError("Reference and target sample times do not match.")
            with np.errstate(over="raise", invalid="raise"):
                differences.append(signals[0].astype(np.float64) - reference[0])
            if trace_report is not None:
                trace_report(i + 1, times, differences[-1])
    if cancel.is_set():
        raise InterruptedError("GPR scan cancelled.")
    return times, np.stack(differences)
