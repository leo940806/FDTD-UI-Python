import threading
import time
import math
import tkinter as tk
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import fdtd_ui
from fdtd import (C, COURANT, EPSILON0, MU0, FDTD, MaterialBlock, MaterialCircle,
                  MaterialSplash, Point, cell_index)
from gpr import run_scan, scan_points


class SceneTests(unittest.TestCase):
    def test_scan_positions_and_validation(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        anchor = Point((0.025, 0.035, 0.045), "Ex")
        for axis, index in (("X", 0), ("Y", 1), ("Z", 2)):
            points = scan_points(anchor, axis, 0.015, 0.05, 0.01, grid.shape, grid.spacing)
            np.testing.assert_allclose([p.position[index] for p in points], [0.015, 0.025, 0.035, 0.045])
            self.assertTrue(all(p.component == "Ex" for p in points))
        reverse = scan_points(anchor, "Y", 0.055, 0.025, 0.01, grid.shape, grid.spacing)
        np.testing.assert_allclose([p.position[1] for p in reverse], [0.055, 0.045, 0.035, 0.025])
        for start, end, resolution in ((0.01, 0.01, 0.01), (0.01, 0.05, 0),
                                       (0.01, 0.1, 0.01), (0.01, 0.05, 0.003),
                                       (0.01, 0.05, float("nan")), (0.01, 0.02, 0.1)):
            with self.subTest(start=start, end=end, resolution=resolution), self.assertRaises(ValueError):
                scan_points(anchor, "X", start, end, resolution, grid.shape, grid.spacing)

    def test_scan_reference_keeps_background_and_subtracts_independent_runs(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        ground = MaterialBlock((0, 0, 0), (0.1, 0.1, 0.05), 6, 1, 0.01)
        void = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0)
        target = MaterialCircle((0.075, 0.075), 0.015, 0.02, 0.04, 4, 1, 0)
        points = scan_points(Point((0.025, 0.045, 0.065), "Ex"), "X", 0.025, 0.065,
                             0.02, grid.shape, grid.spacing)
        progress = []
        times, result = run_scan(fdtd_ui.simulate, "Empty", (ground, void, target), (1, 2), points, 55,
                                 threading.Event(), lambda *args: progress.append(args), grid)
        self.assertEqual(result.shape, (3, 54))
        for i, point in enumerate(points):
            _, reference, _ = fdtd_ui.simulate("Empty", (ground,), (point,), (point,), 55,
                                                threading.Event(), lambda *_: None, grid=grid)
            t, measurement, _ = fdtd_ui.simulate("Empty", (ground, void, target), (point,), (point,), 55,
                                                 threading.Event(), lambda *_: None, grid=grid)
            np.testing.assert_array_equal(times, t)
            np.testing.assert_array_equal(result[i], measurement[0].astype(float) - reference[0])
        self.assertGreater(float(np.max(np.abs(result))), 1e-5)
        self.assertEqual(progress[-1][:3], (3, 3, "Target"))
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            run_scan(fdtd_ui.simulate, "Empty", (ground, void), (1,), points, 5,
                     cancelled, lambda *_: None, grid)
        cancelled.clear()
        phases = []
        def cancel_during_reference(position, count, phase, done, total):
            phases.append(phase)
            cancelled.set()
        with self.assertRaises(InterruptedError):
            run_scan(fdtd_ui.simulate, "Empty", (ground, void), (1,), points, 10,
                     cancelled, cancel_during_reference, grid)
        self.assertEqual(phases, ["Reference"])
        with self.assertRaises(ValueError):
            run_scan(fdtd_ui.simulate, "Empty", (ground,), (), points, 5,
                     threading.Event(), lambda *_: None, grid)

    def test_scan_reports_each_completed_difference_trace(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        materials = (
            MaterialBlock((0, 0, 0), (0.1, 0.1, 0.05), 6, 1, 0),
            MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0),
        )
        points = scan_points(Point((0.025, 0.045, 0.035), "Ex"), "X", 0.025, 0.065,
                             0.02, grid.shape, grid.spacing)
        calls = []
        updates = []

        def simulate(mode, blocks, sources, detectors, nt, cancel, report, grid):
            calls.append(blocks)
            times = np.arange(nt - 1, dtype=np.float64)
            value = float(len(blocks))
            return times, np.full((1, nt - 1), value), None

        times, traces = run_scan(
            simulate, "Empty", materials, (1,), points, 5, threading.Event(),
            lambda *_: None, grid,
            lambda index, sample_times, trace: updates.append(
                (index, len(calls), sample_times.copy(), trace.copy())))

        self.assertEqual([(index, call_count) for index, call_count, *_ in updates],
                         [(1, 2), (2, 4), (3, 6)])
        np.testing.assert_array_equal(updates[-1][2], times)
        np.testing.assert_array_equal(np.stack([update[3] for update in updates]), traces)
        np.testing.assert_array_equal(traces, np.ones((3, 4)))

    def test_parallel_scan_overlaps_phases_and_preserves_trace_order(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        target = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0)
        points = (Point((0.025, 0.045, 0.035), "Ex"), Point((0.045, 0.045, 0.035), "Ex"))
        barrier = threading.Barrier(2, timeout=5)
        target_done = threading.Event()
        completed = []
        traces_reported = []

        def simulate(mode, blocks, sources, detectors, nt, cancel, report, grid):
            barrier.wait()
            if blocks:
                target_done.set()
            elif not target_done.wait(5):
                raise TimeoutError("Target simulation did not finish.")
            completed.append((sources[0], bool(blocks)))
            return np.arange(nt - 1), np.full((1, nt - 1), len(blocks)), None

        def trace_report(index, times, trace):
            self.assertEqual(len(completed), index * 2)
            traces_reported.append((index, trace.copy()))
            target_done.clear()

        times, traces = run_scan(simulate, "Empty", (target,), (0,), points, 5,
                                 threading.Event(), lambda *_: None, grid, trace_report,
                                 parallel=True)
        self.assertEqual([index for index, _ in traces_reported], [1, 2])
        np.testing.assert_array_equal(times, np.arange(4))
        np.testing.assert_array_equal(traces, np.ones((2, 4)))

    def test_parallel_scan_matches_sequential(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        target = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 4, 1, 0)
        points = (Point((0.025, 0.045, 0.035), "Ex"), Point((0.045, 0.045, 0.035), "Ex"))
        args = (fdtd_ui.simulate, "Empty", (target,), (0,), points, 55)
        with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=8):
            sequential = run_scan(*args, threading.Event(), lambda *_: None, grid)
            parallel = run_scan(*args, threading.Event(), lambda *_: None, grid, parallel=True)
        np.testing.assert_array_equal(sequential[0], parallel[0])
        np.testing.assert_array_equal(sequential[1], parallel[1])

    def test_parallel_scan_failure_cancels_other_simulation(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        target = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0)
        point = Point((0.025, 0.045, 0.035), "Ex")
        barrier = threading.Barrier(2, timeout=5)
        stopped = threading.Event()

        def simulate(mode, blocks, sources, detectors, nt, cancel, report, grid):
            barrier.wait()
            if blocks:
                raise ValueError("Target failed")
            if not cancel.wait(5):
                raise TimeoutError("Reference was not cancelled.")
            stopped.set()
            raise InterruptedError("Simulation cancelled.")

        cancel = threading.Event()
        with self.assertRaisesRegex(ValueError, "Target failed"):
            run_scan(simulate, "Empty", (target,), (0,), (point,), 5,
                     cancel, lambda *_: None, grid, parallel=True)
        self.assertTrue(stopped.is_set())
        self.assertTrue(cancel.is_set())

    def test_parallel_scan_cancellation_stops_both_phases(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        target = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0)
        point = Point((0.025, 0.045, 0.035), "Ex")
        barrier = threading.Barrier(2, timeout=5)
        stopped = []

        def simulate(mode, blocks, sources, detectors, nt, cancel, report, grid):
            barrier.wait()
            cancel.set()
            stopped.append(bool(blocks))
            raise InterruptedError("Simulation cancelled.")

        with self.assertRaises(InterruptedError):
            run_scan(simulate, "Empty", (target,), (0,), (point,), 5,
                     threading.Event(), lambda *_: None, grid, parallel=True)
        self.assertCountEqual(stopped, [False, True])

    def test_splash_cell_pattern_fill_and_material_assignment(self):
        grid = fdtd_ui.Grid((20, 20, 10), (0.01, 0.01, 0.01))
        with patch("fdtd_ui.random.sample", side_effect=lambda values, count: list(values)[:count]):
            empty = fdtd_ui.create_splash_cells((0.105, 0.105), 0.045, 10, 0, grid)
            half = fdtd_ui.create_splash_cells((0.105, 0.105), 0.045, 10, 50, grid)
            full = fdtd_ui.create_splash_cells((0.105, 0.105), 0.045, 10, 100, grid)
        self.assertEqual(empty, ())
        self.assertEqual(len(half), int(math.floor(len(full) * 0.5 + 0.5)))
        self.assertEqual(len(set(full)), len(full))
        self.assertEqual({cell[2] for cell in full}, {0.045})
        full_indices = fdtd_ui.splash_cell_indices(MaterialSplash(full, 80, 1, 0.005), grid)
        self.assertTrue(all((i - 10) ** 2 + (j - 10) ** 2 <= 25
                            for i, j, _ in full_indices))

        splash = MaterialSplash(half, 80, 1, 0.005)
        fdtd_ui.validate_splash(splash, grid)
        simulation = FDTD(None, None, grid.shape, grid.spacing, blocks=(splash,), sources=())
        p = simulation.pml
        for i, j, k in fdtd_ui.splash_cell_indices(splash, grid):
            self.assertAlmostEqual(float(simulation.material[0][p+i, p+j, p+k]) / EPSILON0, 80, places=5)
            self.assertAlmostEqual(float(simulation.material[2][p+i, p+j, p+k]), 0.005, places=6)

        with self.assertRaises(ValueError):
            fdtd_ui.validate_splash(MaterialSplash(((0.005, 0.005, 0.005),
                                                    (0.006, 0.006, 0.006)), 80, 1, 0), grid)
        with self.assertRaises(ValueError):
            fdtd_ui.validate_splash(MaterialSplash(((0.205, 0.005, 0.005),), 80, 1, 0), grid)

    def test_splash_round_trips_in_scene_data(self):
        grid = fdtd_ui.Grid((10, 10, 10), (0.01, 0.01, 0.01))
        splash = MaterialSplash(((0.025, 0.035, 0.045), (0.035, 0.035, 0.045)), 80, 1, 0.005)
        document = fdtd_ui.scene_data(
            "Empty", [("Splash", splash)], 8, 0.045,
            fdtd_ui.SliceSettings("Ez", ("xy",), (0.045,), 1), grid)
        parsed = fdtd_ui.parse_scene(json.loads(json.dumps(document)))
        self.assertEqual(parsed[1], [("Splash", splash)])

    def test_colocated_soft_source_pulse_returns_to_baseline(self):
        grid = fdtd_ui.Grid((16, 16, 16))
        for component in ("Ex", "Hx"):
            point = Point((0.075, 0.075, 0.075), component)
            _, signals, _ = fdtd_ui.simulate("Empty", (), (point,), (point,), 251,
                                              threading.Event(), lambda *_: None, grid=grid)
            trace = signals[0]
            peak = np.max(np.abs(trace))
            self.assertGreater(float(peak), 1.0)
            self.assertLess(float(np.max(np.abs(trace[149:]))), float(peak) * 0.01,
                            msg=f"{component} soft source left a persistent offset")

    def test_reference_subtraction_same_scene_and_scatterer(self):
        grid = fdtd_ui.Grid((12, 12, 12))
        point = Point((0.045, 0.045, 0.045), "Ex")
        block = MaterialBlock((0.07, 0.03, 0.03), (0.09, 0.06, 0.06), 6, 1, 0)
        settings = fdtd_ui.SliceSettings("Ex", ("xy",), (0.045,), 5)
        document = fdtd_ui.scene_data("Empty", [("Source & Detector", point)], 75, 0.045, settings, grid)
        self.assertEqual(fdtd_ui.parse_scene(json.loads(json.dumps(document)))[1],
                         [("Source & Detector", point)])

        def run(blocks):
            return fdtd_ui.simulate("Empty", blocks, (point,), (point,), 75, threading.Event(),
                                    lambda *_: None, settings, grid)

        times, baseline, _ = run(())
        _, repeat, _ = run(())
        _, target, _ = run((block,))
        np.testing.assert_array_equal(repeat - baseline, np.zeros_like(baseline))
        self.assertGreater(float(np.max(np.abs(target - baseline))), 1e-5)
        self.assertEqual(times.shape, (74,))

    def test_parallel_simulation_matches_detector_and_slice_outputs(self):
        grid = fdtd_ui.Grid((10, 10, 10))
        sources = (Point((0.025, 0.025, 0.025), "Ex"),
                   Point((0.045, 0.025, 0.025), "Hz"))
        detectors = (sources[0], sources[1], Point((0.035, 0.025, 0.025), "Ey"))
        block = MaterialBlock((0.02, 0.02, 0.02), (0.06, 0.06, 0.06), 4, 1, 0.1)
        settings = fdtd_ui.SliceSettings("Ex", ("xy", "xz", "yz"), (0.025, 0.025, 0.025), 2)

        def run(max_workers=3):
            return fdtd_ui.simulate("Empty", (block,), sources, detectors, 10, threading.Event(),
                                    lambda *_: None, settings, grid, max_workers=max_workers)

        sequential = run(1)
        with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=8):
            parallel = run(8)
        np.testing.assert_array_equal(parallel[0], sequential[0])
        np.testing.assert_array_equal(parallel[1], sequential[1])
        self.assertEqual(parallel[2].keys(), sequential[2].keys())
        for key in parallel[2]:
            np.testing.assert_array_equal(parallel[2][key], sequential[2][key], err_msg=key)

    def test_parallel_cancellation_releases_workers(self):
        source = Point((0.025, 0.025, 0.025), "Ex")
        grid = fdtd_ui.Grid((10, 10, 10))
        simulation = FDTD(None, None, grid.shape, grid.spacing, sources=(source,))
        cancel = threading.Event()
        cancel.set()
        with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=4), \
             patch("fdtd_ui.build_simulation", return_value=simulation):
            with self.assertRaises(InterruptedError):
                fdtd_ui.simulate("Empty", (), (source,), (source,), 5, cancel, lambda *_: None, grid=grid)
        self.assertIsNone(simulation._executor)

    def test_circle_scene_solver_and_overlap(self):
        grid = fdtd_ui.Grid((10, 10, 10), (0.01, 0.02, 0.01))
        circle = MaterialCircle((0.045, 0.09), 0.03, 0.02, 0.05, 4, 2, 0.1)
        override = MaterialBlock((0.04, 0.08, 0.03), (0.05, 0.10, 0.04), 3, 1, 0)
        settings = fdtd_ui.SliceSettings("Ex", ("xy",), (0.025,), 1)
        objects = [("Circle", circle), ("Block", override)]
        scene = fdtd_ui.scene_data("Empty", objects, 8, 0.025, settings, grid)
        self.assertEqual(fdtd_ui.parse_scene(json.loads(json.dumps(scene)))[1], objects)
        point = Point((0.045, 0.09, 0.025), "Ex")
        _, _, recording = fdtd_ui.simulate("Empty", (circle,), (point,), (point,), 4,
                                           threading.Event(), lambda *_: None, settings, grid)
        self.assertAlmostEqual(float(recording["epsilon_r_0"][4 + 2, 4 + 2]), 4, places=5)
        sim = FDTD(None, None, grid.shape, grid.spacing, blocks=(circle, override), sources=())
        p = sim.pml
        x = (np.arange(10) + 0.5) * 0.01
        y = (np.arange(10) + 0.5) * 0.02
        expected = np.hypot(x[:, None] - circle.center[0],
                            y[None, :] - circle.center[1]) <= circle.radius
        actual = sim.material[0][p:p+10, p:p+10, p+2] / EPSILON0
        np.testing.assert_array_equal(np.isclose(actual, 4), expected)
        self.assertAlmostEqual(float(sim.material[0][p+4, p+4, p+3]) / EPSILON0, 3, places=5)
        self.assertAlmostEqual(float(sim.material[0][p+4, p+4, p+5]) / EPSILON0, 1, places=5)
        reverse = FDTD(None, None, grid.shape, grid.spacing, blocks=(override, circle), sources=())
        self.assertAlmostEqual(float(reverse.material[0][p+4, p+4, p+3]) / EPSILON0, 4, places=5)
        boundary = MaterialCircle((2.5, 2.5), 1, 1, 3, 4, 1, 0)
        unit_grid = fdtd_ui.Grid((6, 6, 6), (1, 1, 1))
        fdtd_ui.validate_block(boundary, unit_grid)
        boundary_sim = FDTD(None, None, unit_grid.shape, unit_grid.spacing, blocks=(boundary,), sources=())
        p2 = boundary_sim.pml
        disk = boundary_sim.material[0][p2:p2+6, p2:p2+6, p2+1] / EPSILON0
        self.assertEqual(np.count_nonzero(np.isclose(disk, 4)), 5)
        self.assertTrue(np.isclose(disk[3, 2], 4))
        self.assertTrue(np.isclose(disk[2, 3], 4))
        for invalid in (
            MaterialCircle((0.045, 0.09), 0, 0.02, 0.05, 4, 1, 0),
            MaterialCircle((0.005, 0.09), 0.03, 0.02, 0.05, 4, 1, 0),
            MaterialCircle((0.04, 0.08), 0.001, 0.02, 0.05, 4, 1, 0),
        ):
            with self.subTest(circle=invalid):
                with self.assertRaises(ValueError):
                    fdtd_ui.validate_block(invalid, grid)
                with self.assertRaises(ValueError):
                    FDTD(None, None, grid.shape, grid.spacing, blocks=(invalid,), sources=())

    def test_custom_grid_validation_scene_and_simulation(self):
        grid = fdtd_ui.grid_from_extents((0.24, 0.16, 0.18), (0.02, 0.02, 0.03))
        self.assertEqual(grid.shape, (12, 8, 6))
        source = Point((0.07, 0.05, 0.07), "Ex")
        block = MaterialBlock((0.1, 0.04, 0.03), (0.14, 0.08, 0.09), 4, 1, 0.01)
        settings = fdtd_ui.SliceSettings("Ex", ("xy", "xz", "yz"), (0.07, 0.05, 0.07), 2)
        objects = [("Block", block), ("Source", source), ("Detector", source)]
        document = fdtd_ui.scene_data("Empty", objects, 8, 0.07, settings, grid)
        self.assertEqual(fdtd_ui.parse_scene(json.loads(json.dumps(document))),
                         ("Empty", objects, 8, 0.07, settings, grid))
        times, signals, data = fdtd_ui.simulate("Empty", (block,), (source,), (source,), 8,
                                                threading.Event(), lambda *_: None, settings, grid)
        dt = COURANT / (C * math.sqrt(sum(1 / d**2 for d in grid.spacing)))
        np.testing.assert_allclose(times[0], dt, rtol=1e-12)
        np.testing.assert_array_equal(data["spacing"], grid.spacing)
        np.testing.assert_array_equal(data["indices"], [4, 4, 5])
        self.assertGreater(float(signals[0, 1]), 0)
        self.assertTrue(np.any(data["epsilon_r_0"] == np.float32(4)))
        for extents, spacing in [
            ((0.25, 0.16, 0.18), (0.02, 0.02, 0.03)),
            ((0.0, 0.16, 0.18), (0.02, 0.02, 0.03)),
            ((0.24, 0.16, 0.18), (0.02, float("nan"), 0.03)),
            ((0.06, 0.16, 0.18), (0.02, 0.02, 0.03)),
        ]:
            with self.subTest(extents=extents, spacing=spacing), self.assertRaises(ValueError):
                fdtd_ui.grid_from_extents(extents, spacing)
        with self.assertRaisesRegex(ValueError, "PCB mode"):
            fdtd_ui.build_simulation("PCB", (), (), grid)
        document["grid_shape"] = [12, 8.5, 6]
        with self.assertRaises(ValueError):
            fdtd_ui.parse_scene(document)

    def test_blocks_and_multiple_sources_use_physical_coordinates(self):
        block = MaterialBlock((0.02, 0.02, 0.02), (0.04, 0.04, 0.04), 4, 2, 0.1)
        override = MaterialBlock((0.03, 0.03, 0.03), (0.04, 0.04, 0.04), 3, 1, 0)
        points = (Point((0.025, 0.025, 0.025), "Ex"), Point((0.065, 0.035, 0.045), "Hz"))
        sim = FDTD(None, None, (10, 10, 10), blocks=(block, override), sources=points)
        eps, mu, sigma = sim.material
        inside = (sim.pml + 2, sim.pml + 2, sim.pml + 2)
        overlap = (sim.pml + 3, sim.pml + 3, sim.pml + 3)
        outside = (sim.pml + 4, sim.pml + 4, sim.pml + 4)
        self.assertAlmostEqual(float(eps[inside]) / EPSILON0, 4, places=5)
        self.assertAlmostEqual(float(mu[inside]) / MU0, 2, places=5)
        self.assertAlmostEqual(float(sigma[inside]), 0.1, places=5)
        self.assertAlmostEqual(float(eps[overlap]) / EPSILON0, 3, places=5)
        self.assertEqual(float(sigma[outside]), 0)
        pml_mask = np.ones(sigma.shape, dtype=bool)
        pml_mask[sim.pml:-sim.pml, sim.pml:-sim.pml, sim.pml:-sim.pml] = False
        self.assertFalse(np.any(sigma[pml_mask]))
        sim.step(2)
        for point in points:
            component, index = sim.point_index(point)
            self.assertAlmostEqual(float(getattr(sim, component)[index]),
                                   10 * np.exp(-0.5 * ((2 - 50) / (50 / 2.35482))**2), places=5)
        self.assertEqual(np.count_nonzero(sim.ex), 1)

    def test_invalid_scene_is_rejected(self):
        bad_blocks = (
            MaterialBlock((0, 0, 0), (0.02, 0.02, 0.02), 0.5, 1, 0),
            MaterialBlock((0, 0, 0), (0.02, 0.02, 0.02), 1, 1, -1),
            MaterialBlock((0, 0, 0), (0.004, 0.02, 0.02), 1, 1, 0),
            MaterialBlock((0, 0, 0), (0.11, 0.02, 0.02), 1, 1, 0),
            MaterialBlock((0, 0, 0), (0.02, 0.02, 0.02), 1, 1, 1e100),
        )
        for block in bad_blocks[:-1]:
            with self.subTest(block=block), self.assertRaises(ValueError):
                FDTD(None, None, (10, 10, 10), blocks=(block,), sources=())
        with self.assertRaises(FloatingPointError):
            FDTD(None, None, (10, 10, 10), blocks=(bad_blocks[-1],), sources=())
        stable = MaterialBlock((0, 0, 0), (0.02, 0.02, 0.02), 0.9, 1, 0)
        FDTD(None, None, (10, 10, 10), blocks=(stable,), sources=())
        point = Point((0.025, 0.025, 0.025), "Ex")
        with self.assertRaisesRegex(ValueError, "Two sources"):
            FDTD(None, None, (10, 10, 10), sources=(point, point))
        with self.assertRaises(ValueError):
            FDTD(None, None, (10, 10, 10), sources=(Point((0.1, 0, 0), "Ex"),))

    def test_grid_line_coordinates_are_not_shifted_by_float_roundoff(self):
        self.assertEqual(cell_index(0.29, 100, 0.01), 29)
        self.assertEqual(cell_index(0.29 - 1e-8, 100, 0.01), 28)
        self.assertEqual(cell_index(0, 100, 0.01), 0)
        with self.assertRaises(ValueError):
            cell_index(1, 100, 0.01)

    def test_multiple_detectors_and_cancellation(self):
        source = Point((0.025, 0.025, 0.025), "Ex")
        detectors = (source, Point((0.025, 0.025, 0.025), "Hz"))
        progress = []
        grid = fdtd_ui.Grid((10, 10, 10))
        times, signals, recording = fdtd_ui.simulate("Empty", (), (source,), detectors, 10,
                                                     threading.Event(), lambda n, total: progress.append((n, total)), grid=grid)
        self.assertIsNone(recording)
        self.assertEqual(signals.shape, (2, 9))
        self.assertEqual(times.shape, (9,))
        self.assertGreater(float(signals[0, 1]), 0)
        self.assertEqual(progress[-1], (8, 8))
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError):
            fdtd_ui.simulate("Empty", (), (source,), detectors, 10, cancel, lambda *_: None, grid=grid)

    def test_recorded_slices_match_scene_and_actual_solver_steps(self):
        source = Point((0.025, 0.025, 0.025), "Ex")
        block = MaterialBlock((0.04, 0.02, 0.02), (0.06, 0.04, 0.04), 4, 1, 0.1)
        settings = fdtd_ui.SliceSettings("Ex", ("xy", "xz", "yz"), (0.025, 0.025, 0.025), 2)
        grid = fdtd_ui.Grid((10, 10, 10))
        _, signals, data = fdtd_ui.simulate("Empty", (block,), (source,), (source,), 8,
                                             threading.Event(), lambda *_: None, settings, grid)
        self.assertIsNotNone(data)
        self.assertEqual(list(data["samples"]), [1, 3, 5, 7])
        sim = FDTD(None, None, (10, 10, 10), blocks=(block,), sources=(source,))
        indices = [sim.pml + 3] * 3
        self.assertEqual(list(data["indices"]), indices)
        for sample_index, t in enumerate(data["samples"]):
            while sim.time_index < t:
                sim.step(sim.time_index + 1)
            p = indices[0] - 1
            for i, expected in enumerate((sim.ex[:, :, p], sim.ex[:, p, :], sim.ex[p, :, :])):
                np.testing.assert_array_equal(data[f"slice_{i}"][sample_index], expected)
        self.assertTrue(np.any(data["slice_0"]))
        self.assertGreater(float(signals[0, 1]), 0)
        self.assertTrue(np.any(data["epsilon_r_0"] == np.float32(4)))

    def test_scene_json_round_trip_and_validation(self):
        objects = [("Block", MaterialBlock((0.1, 0.2, 0.1), (0.3, 0.4, 0.3), 4.2, 1, 0.1)),
                   ("Source", Point((0.12, 0.25, 0.2), "Ex")),
                   ("Detector", Point((0.2, 0.3, 0.2), "Hz"))]
        settings = fdtd_ui.SliceSettings("Ey", ("xy", "yz"), (0.25, 0.3), 3)
        document = fdtd_ui.scene_data("PCB", objects, 300, 0.25, settings)
        self.assertEqual(fdtd_ui.parse_scene(json.loads(json.dumps(document))),
                         ("PCB", objects, 300, 0.25, settings, fdtd_ui.Grid()))
        invalid = json.loads(json.dumps(document))
        invalid["objects"][0]["properties"]["upper"][2] = 0.9
        with self.assertRaises(ValueError):
            fdtd_ui.parse_scene(invalid)
        invalid = json.loads(json.dumps(document))
        invalid["animation"]["interval"] = 0
        with self.assertRaises(ValueError):
            fdtd_ui.parse_scene(invalid)


class DesktopTests(unittest.TestCase):
    def test_gpr_scan_validates_splash_as_target_and_background(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            for variable in editor.grid_extents:
                variable.set("0.1")
            editor.apply_grid()
            editor.steps.set("8")
            ground = MaterialBlock((0, 0, 0), (0.1, 0.1, 0.05), 6, 1, 0)
            anchor = Point((0.025, 0.025, 0.065), "Ex")
            for selected, invalid in ((0, False), (1, False), (1, True)):
                with self.subTest(selected=selected, invalid=invalid):
                    splash = MaterialSplash(((0.035, 0.035, 0.025),), -1 if invalid else 4, 1, 0)
                    editor.objects = [("Block", ground), ("Splash", splash), ("Source & Detector", anchor)]
                    editor.gpr_parallel.set(selected == 1 and not invalid)
                    editor.open_gpr_scan()
                    dialog = next(w for w in root.winfo_children() if isinstance(w, tk.Toplevel))
                    entries = [w for w in dialog.winfo_children() if type(w) is tk.ttk.Entry]
                    for entry, value in zip(entries, ("0.015", "0.025", "0.01")):
                        entry.delete(0, "end")
                        entry.insert(0, value)
                    targets = next(w for w in dialog.winfo_children() if isinstance(w, tk.Listbox))
                    targets.selection_set(selected)
                    button = next(w for w in dialog.winfo_children()
                                  if isinstance(w, tk.ttk.Button) and w.cget("text") == "Run GPR scan")
                    with patch.object(root, "report_callback_exception") as callback_error, \
                         patch.object(editor, "initialize_live_radargram"), \
                         patch.object(editor, "update_live_radargram"), \
                         patch("fdtd_ui.messagebox.showerror") as error, \
                         patch("fdtd_ui.simulate", wraps=fdtd_ui.simulate) as simulate:
                        button.invoke()
                        callback_error.assert_not_called()
                        if invalid:
                            error.assert_called_once()
                            self.assertIn("epsilon_r", error.call_args.args[1])
                            self.assertFalse(editor.worker.is_alive())
                            dialog.destroy()
                        else:
                            self.assertIsNotNone(editor.worker)
                            editor.worker.join(timeout=20)
                            self.assertFalse(editor.worker.is_alive())
                            editor.poll()
                            error.assert_not_called()
                            self.assertEqual(editor.status.get(), "GPR scan complete.")
                            expected_background = (splash,) if selected == 0 else (ground,)
                            self.assertCountEqual([call.args[1] for call in simulate.call_args_list],
                                                  [expected_background, (ground, splash)] * 2)
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_properties_follow_object_kind_and_right_click_selection(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            editor.objects = [
                ("Block", MaterialBlock((0.1, 0.1, 0.1), (0.2, 0.2, 0.2), 4, 1, 0)),
                ("Circle", MaterialCircle((0.5, 0.5), 0.05, 0.1, 0.3, 4, 1, 0)),
                ("Source", Point((0.8, 0.8, 0.2), "Ex")),
            ]
            editor.update_list()
            root.update()

            editor.select_object(0)
            root.update()
            self.assertTrue(editor.property_fields["x1"][1].winfo_ismapped())
            self.assertFalse(editor.property_fields["radius"][1].winfo_ismapped())
            self.assertFalse(editor.property_fields["component"][1].winfo_ismapped())

            left, top, width, height = editor.bounds()
            x = int(left + 0.5 * width)
            y = int(top + (1 - 0.5) * height)
            editor.canvas.event_generate("<Button-3>", x=x, y=y)
            root.update()
            self.assertEqual(editor.selected, 1)
            self.assertTrue(editor.property_fields["radius"][1].winfo_ismapped())
            self.assertFalse(editor.property_fields["x1"][1].winfo_ismapped())
            self.assertFalse(editor.property_fields["component"][1].winfo_ismapped())

            row = editor.listbox.bbox(2)
            editor.listbox.event_generate("<Button-3>", x=row[0] + 4, y=row[1] + row[3] // 2)
            root.update()
            self.assertEqual(editor.selected, 2)
            self.assertTrue(editor.property_fields["component"][1].winfo_ismapped())
            self.assertFalse(editor.property_fields["epsilon_r"][1].winfo_ismapped())
            self.assertFalse(editor.material_row.winfo_ismapped())
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_gpr_scan_dialog_progress_and_radargram(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            for variable in editor.grid_extents:
                variable.set("0.1")
            editor.apply_grid()
            editor.steps.set("8")
            editor.max_workers.set("1")
            anchor = Point((0.025, 0.025, 0.065), "Ex")
            ground = MaterialBlock((0, 0, 0), (0.1, 0.1, 0.05), 6, 1, 0)
            void = MaterialBlock((0.03, 0.03, 0.02), (0.06, 0.06, 0.04), 1, 1, 0)
            editor.objects = [("Block", ground), ("Block", void), ("Source & Detector", anchor)]
            root.update()
            editor.open_gpr_scan()
            dialog = next(w for w in root.winfo_children() if isinstance(w, tk.Toplevel))
            self.assertFalse(editor.gpr_parallel.get())
            parallel_option = next(w for w in dialog.winfo_children()
                                   if isinstance(w, tk.ttk.Checkbutton))
            parallel_option.invoke()
            self.assertTrue(editor.gpr_parallel.get())
            entries = [w for w in dialog.winfo_children() if type(w) is tk.ttk.Entry]
            for entry, value in zip(entries, ("0.015", "0.035", "0.01")):
                entry.delete(0, "end")
                entry.insert(0, value)
            target_list = next(w for w in dialog.winfo_children() if isinstance(w, tk.Listbox))
            target_list.selection_set(1)
            button = next(w for w in dialog.winfo_children()
                          if isinstance(w, tk.ttk.Button) and w.cget("text") == "Run GPR scan")
            with patch("fdtd_ui.math.prod", return_value=2_000_000), \
                 patch("fdtd_ui.messagebox.askyesno", return_value=False) as warning:
                button.invoke()
                self.assertIn("two concurrent simulations", warning.call_args.args[1])
                self.assertIsNone(editor.worker)
            with patch.object(editor, "plot_radargram") as plot, \
                 patch("fdtd_ui.simulate", wraps=fdtd_ui.simulate) as simulate, \
                 patch("fdtd_ui.run_scan", wraps=run_scan) as scan:
                button.invoke()
                editor.worker.join(timeout=20)
                self.assertFalse(editor.worker.is_alive())
                editor.poll()
                plot.assert_not_called()
                self.assertTrue(scan.call_args.kwargs["parallel"])
                self.assertEqual(len(simulate.call_args_list), 6)
                self.assertTrue(all(call.kwargs["max_workers"] == 1 for call in simulate.call_args_list))
            self.assertEqual(editor.status.get(), "GPR scan complete.")
            axis, points, times, traces, _ = editor.last_radargram
            self.assertEqual(axis, "X")
            self.assertEqual(traces.shape, (3, 7))
            self.assertEqual(str(editor.radargram_button.cget("state")), "normal")
            self.assertEqual(editor.display_tabs.select(), str(editor.live_radargram_tab))
            self.assertEqual(len(editor.live_radargram["traces"]), 3)
            editor.live_radargram_style_control.set("Grayscale")
            editor.live_radargram_style_control.event_generate("<<ComboboxSelected>>")
            root.update()
            self.assertEqual(editor.live_radargram_image.get_cmap().name, "gray_r")
            editor.radargram_button.invoke()
            root.update()
            plot = next(w for w in root.winfo_children()
                        if isinstance(w, tk.Toplevel) and w.title().startswith("GPR radargram"))
            save = next(w for w in plot.winfo_children()
                        if isinstance(w, tk.ttk.Button) and w.cget("text") == "Save radargram data")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "radargram.npz"
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(path)):
                    save.invoke()
                with np.load(path, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["traces"], traces)
                    np.testing.assert_array_equal(data["times_s"], times)
                    np.testing.assert_array_equal(data["positions_m"], [p.position for p in points])
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_splash_tool_click_generation_and_material_assignment(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            editor.tool.set("Splash")
            editor.splash_diameter.set("4")
            editor.splash_fill.set("100")
            left, top, width, height = editor.bounds()
            x, y = int(left + 0.5 * width), int(top + 0.5 * height)
            editor.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
            editor.canvas.event_generate("<ButtonRelease-1>", x=x, y=y)
            root.update()
            self.assertEqual(editor.objects[0][0], "Splash")
            splash = editor.objects[0][1]
            self.assertIsInstance(splash, MaterialSplash)
            self.assertEqual(len(splash.cells), 13)
            self.assertEqual(splash.epsilon_r, 4.2)
            self.assertEqual(str(editor.splash_diameter.get()), "4")
            self.assertIn("one cell thick", editor.status.get())
            editor.material_choice.set("Water")
            editor.choose_material()
            editor.assign_material()
            self.assertEqual(editor.objects[0][1].epsilon_r, 80)
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_save_select_reference_and_plot_difference(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            self.assertEqual(str(editor.plot_detector_button.cget("state")), "disabled")
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.plot_detector()
                error.assert_called_once()
            for variable in editor.grid_extents:
                variable.set("0.1")
            for variable in editor.grid_spacing:
                variable.set("0.01")
            editor.apply_grid()
            editor.view_z.set("0.025")
            for variable in editor.slice_positions.values():
                variable.set("0.025")
            editor.values["x0"].set("0.025")
            editor.values["y0"].set("0.025")
            editor.values["z0"].set("0.025")
            editor.tool.set("Source & Detector")
            editor.add_using_form()
            editor.steps.set("8")

            def finish():
                editor.worker.join(timeout=20)
                self.assertFalse(editor.worker.is_alive())
                editor.poll()
                root.update()

            with tempfile.TemporaryDirectory() as directory, \
                 patch.object(editor, "show_results") as results, \
                 patch.object(editor, "play_last"):
                editor.start()
                finish()
                self.assertEqual(results.call_args.kwargs["difference"], False)
                original = results.call_args.args[1].copy()
                self.assertEqual(str(editor.plot_detector_button.cget("state")), "normal")
                editor.objects.clear()
                editor.plot_detector_button.invoke()
                np.testing.assert_array_equal(results.call_args.args[1], original)
                self.assertEqual(results.call_args.args[2], (Point((0.025, 0.025, 0.025), "Ex"),))
                self.assertFalse(results.call_args.kwargs["difference"])
                editor.objects.append(("Source & Detector", Point((0.025, 0.025, 0.025), "Ex")))
                path = Path(directory) / "reference.json"
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(path)):
                    editor.save_reference()
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(path)):
                    editor.open_reference()
                self.assertTrue(editor.use_reference.get())
                editor.start()
                finish()
                self.assertTrue(results.call_args.kwargs["difference"])
                np.testing.assert_array_equal(results.call_args.args[1], np.zeros_like(original))
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(path)):
                    editor.save_reference()
                _, _, saved = fdtd_ui.load_reference(str(path))
                np.testing.assert_array_equal(saved, original)
                editor.tool.set("Block")
                for name, value in (("x0", "0.02"), ("y0", "0.02"), ("z0", "0.02"),
                                    ("x1", "0.04"), ("y1", "0.04"), ("z1", "0.04")):
                    editor.values[name].set(value)
                editor.add_using_form()
                editor.start()
                finish()
                self.assertGreater(float(np.max(np.abs(results.call_args.args[1]))), 1e-6)
                np.testing.assert_allclose(results.call_args.args[1],
                                           editor.last_reference_data[2].astype(float) - original)
                difference = results.call_args.args[1].copy()
                editor.use_reference.set(False)
                editor.plot_detector_button.invoke()
                np.testing.assert_array_equal(results.call_args.args[1], difference)
                self.assertTrue(results.call_args.kwargs["difference"])
                editor.use_reference.set(True)
                editor.steps.set("9")
                with patch("fdtd_ui.messagebox.showerror") as error:
                    old_worker = editor.worker
                    editor.start()
                    error.assert_called_once()
                    self.assertIs(editor.worker, old_worker)
                editor.plot_detector_button.invoke()
                np.testing.assert_array_equal(results.call_args.args[1], difference)
                editor.steps.set("8")
                previous = dict(editor.reference_data[0], source_model="soft-field-increment-v1")
                editor.reference_data = (previous, editor.reference_data[1], editor.reference_data[2])
                with patch("fdtd_ui.messagebox.showerror") as error:
                    old_worker = editor.worker
                    editor.start()
                    error.assert_called_once()
                    self.assertIs(editor.worker, old_worker)
                editor.use_reference.set(False)
                editor.start()
                finish()
                self.assertFalse(results.call_args.kwargs["difference"])
                document = json.loads(path.read_text(encoding="utf-8"))
                document["signals"] = [[float("nan")]]
                path.write_text(json.dumps(document), encoding="utf-8")
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(path)), \
                     patch("fdtd_ui.messagebox.showerror") as error:
                    editor.open_reference()
                    error.assert_called_once()
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_3d_view_tracks_scene_and_preserves_xy_editing(self):
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        class RecordingPoly(Poly3DCollection):
            def __init__(self, faces, **kwargs):
                self.faces = faces
                super().__init__(faces, **kwargs)

        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            editor.open_3d_view()
            root.update()
            window, axes, canvas, notice = editor.viewer_3d
            editor.open_3d_view()
            self.assertIs(editor.viewer_3d[0], window)
            self.assertEqual(len(axes.collections), 0)
            self.assertEqual(axes.get_zlim3d(), (0, 0.5))

            editor.tool.set("Block")
            left, top, width, height = editor.bounds()
            editor.canvas.event_generate("<ButtonPress-1>", x=int(left + 0.2 * width),
                                         y=int(top + 0.8 * height))
            with patch("mpl_toolkits.mplot3d.art3d.Poly3DCollection", RecordingPoly):
                editor.canvas.event_generate("<ButtonRelease-1>", x=int(left + 0.4 * width),
                                             y=int(top + 0.6 * height))
            block = editor.objects[0][1]
            vertices = np.asarray(axes.collections[0].faces).reshape(-1, 3)
            np.testing.assert_allclose(vertices.min(axis=0), block.lower)
            np.testing.assert_allclose(vertices.max(axis=0), block.upper)
            root.update()
            self.assertEqual(editor.objects[0][0], "Block")
            self.assertEqual(len(axes.collections), 1)

            axes.view_init(elev=15, azim=35)
            axes.set_xlim3d(0.1, 0.7)
            editor.tool.set("Circle")
            editor.values["x0"].set("0.5")
            editor.values["y0"].set("0.5")
            editor.values["radius"].set("0.1")
            with patch("mpl_toolkits.mplot3d.art3d.Poly3DCollection", RecordingPoly):
                editor.add_using_form()
            circle = editor.objects[1][1]
            faces = axes.collections[1].faces
            vertices = np.concatenate([np.asarray(face) for face in faces])
            np.testing.assert_allclose(vertices.min(axis=0), circle.lower, atol=1e-12)
            np.testing.assert_allclose(vertices.max(axis=0), circle.upper, atol=1e-12)
            np.testing.assert_allclose(np.hypot(vertices[:, 0] - circle.center[0],
                                               vertices[:, 1] - circle.center[1]), circle.radius)
            root.update()
            self.assertEqual(len(axes.collections), 2)
            self.assertAlmostEqual(axes.elev, 15)
            self.assertAlmostEqual(axes.azim, 35)
            np.testing.assert_allclose(axes.get_xlim3d(), (0.1, 0.7))
            editor.tool.set("Source")
            editor.add_using_form()
            editor.tool.set("Detector")
            editor.add_using_form()
            root.update()
            self.assertEqual([text.get_text() for text in axes.texts], [" S3 Ex", " D4 Ex"])
            np.testing.assert_allclose(axes.lines[0].get_data_3d(), [[0.5], [0.5], [0.2]])

            editor.delete_selected()
            root.update()
            self.assertEqual([text.get_text() for text in axes.texts], [" S3 Ex"])
            editor.selected = 1
            editor.set_form(editor.objects[1][1])
            editor.values["radius"].set("0.15")
            editor.apply_selected()
            root.update()
            self.assertEqual(editor.viewer_3d_state[2][1][1].radius, 0.15)
            editor.mode.set("PCB")
            editor.draw()
            self.assertIn("PCB bitmap geometry is not shown", notice.cget("text"))
            editor.mode.set("Empty")
            editor.grid_extents[0].set("1.2")
            editor.apply_grid()
            root.update()
            np.testing.assert_allclose(axes.get_xlim3d(), (0, 1.2))
            scene = fdtd_ui.scene_data("Empty", [("Detector", Point((0.3, 0.4, 0.1), "Hz"))],
                                       10, 0.25, editor.settings(), editor.grid)
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "scene.json"
                path.write_text(json.dumps(scene), encoding="utf-8")
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(path)):
                    editor.open_scene()
                root.update()
                self.assertEqual(len(axes.collections), 0)
                self.assertEqual([text.get_text() for text in axes.texts], [" D1 Hz"])
                np.testing.assert_allclose(axes.lines[0].get_data_3d(), [[0.3], [0.4], [0.1]])
            root.tk.call(window.protocol("WM_DELETE_WINDOW"))
            self.assertIsNone(editor.viewer_3d)
            editor.open_3d_view()
            root.update()
            self.assertEqual([text.get_text() for text in editor.viewer_3d[1].texts], [" D1 Hz"])
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_circle_two_click_preview_edit_and_cancel(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            canvas = editor.canvas
            left, top, width, height = editor.bounds()

            def pixel(x, y):
                return int(left + x * width), int(top + (1 - y) * height)

            def click(x, y):
                px, py = pixel(x, y)
                canvas.event_generate("<ButtonPress-1>", x=px, y=py)
                canvas.event_generate("<ButtonRelease-1>", x=px, y=py)
                root.update()

            editor.tool.set("Circle")
            click(0.5, 0.5)
            self.assertEqual(editor.objects, [])
            px, py = pixel(0.6, 0.5)
            canvas.event_generate("<Motion>", x=px, y=py)
            self.assertTrue(canvas.find_withtag("drag_preview"))
            click(0.6, 0.5)
            self.assertEqual(len(editor.objects), 1)
            kind, circle = editor.objects[0]
            self.assertEqual(kind, "Circle")
            self.assertIsInstance(circle, MaterialCircle)
            self.assertAlmostEqual(circle.radius, 0.1, delta=0.005)
            editor.values["radius"].set("0.15")
            editor.apply_selected()
            self.assertEqual(editor.objects[0][1].radius, 0.15)
            editor.material_choice.set("Water")
            editor.choose_material()
            editor.assign_material()
            self.assertEqual(editor.objects[0][1].epsilon_r, 80)
            editor.objects.extend([("Source", Point((0.5, 0.5, 0.25), "Ex")),
                                   ("Detector", Point((0.5, 0.5, 0.25), "Ex"))])
            editor.steps.set("3")
            editor.max_workers.set("2")
            with patch.object(fdtd_ui, "simulate", side_effect=ValueError("test run")) as simulate:
                editor.start()
                editor.worker.join(timeout=10)
                self.assertFalse(editor.worker.is_alive())
                self.assertEqual(simulate.call_args.args[1], (editor.objects[0][1],))
                self.assertEqual(simulate.call_args.kwargs["max_workers"], 2)
                self.assertEqual(editor.messages.get_nowait()[0], "error")
            editor.objects = editor.objects[:1]
            editor.tool.set("Select")
            click(0.5, 0.5)
            self.assertEqual(editor.selected, 0)
            editor.tool.set("Circle")
            click(0.3, 0.3)
            editor.tool.set("Block")
            editor.tool.set("Circle")
            click(0.4, 0.4)
            self.assertEqual(len(editor.objects), 1)
            with patch("fdtd_ui.messagebox.showerror") as error:
                click(0.4, 0.4)
                error.assert_called_once()
            self.assertEqual(len(editor.objects), 1)
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_detector_plot_time_gain(self):
        from matplotlib.figure import Figure

        root = tk.Tk()
        try:
            root.withdraw()
            figure = Figure()
            editor = object.__new__(fdtd_ui.Editor)
            editor.root = root
            times = np.array([1e-9, 2e-9, 3e-9, 4e-9])
            signals = np.array([[0, 1, -0.01, 1e-12], [0, -1, 0.1, 0]], dtype=np.float32)
            original = signals.copy()
            detectors = (Point((0, 0, 0), "Ex"), Point((0, 0, 0), "Hz"))
            with patch("matplotlib.figure.Figure", return_value=figure):
                editor.show_results(times, signals, detectors)
            window = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
            controls = window.winfo_children()[0]
            entries = [child for child in controls.winfo_children() if isinstance(child, tk.ttk.Entry)]
            button = next(child for child in controls.winfo_children() if isinstance(child, tk.ttk.Button))
            electric, magnetic = figure.axes
            np.testing.assert_array_equal(electric.lines[0].get_ydata(), signals[0])
            np.testing.assert_array_equal(magnetic.lines[0].get_ydata(), signals[1])
            np.testing.assert_allclose(electric.lines[0].get_xdata(), [1, 2, 3, 4])
            np.testing.assert_allclose(magnetic.lines[0].get_xdata(), [1.5, 2.5, 3.5, 4.5])
            self.assertEqual(electric.get_ylabel(), "E (V/m)")
            self.assertEqual(magnetic.get_ylabel(), "H (A/m)")

            for entry, value in zip(entries, ("2", "20")):
                entry.delete(0, "end")
                entry.insert(0, value)
            button.invoke()
            np.testing.assert_allclose(electric.lines[0].get_ydata(), [0, 1, -0.1, 1e-10], rtol=1e-6)
            np.testing.assert_allclose(magnetic.lines[0].get_ydata(), [0, -np.sqrt(10), np.sqrt(10), 0],
                                       rtol=1e-6)
            np.testing.assert_array_equal(signals, original)
            button.invoke()
            np.testing.assert_allclose(electric.lines[0].get_ydata(), [0, 1, -0.1, 1e-10], rtol=1e-6)

            for value in ("-1", "nan", "1e9"):
                with self.subTest(value=value), patch("fdtd_ui.messagebox.showerror") as error:
                    entries[1].delete(0, "end")
                    entries[1].insert(0, value)
                    button.invoke()
                    error.assert_called_once()
            np.testing.assert_allclose(electric.lines[0].get_ydata(), [0, 1, -0.1, 1e-10], rtol=1e-6)
            entries[1].delete(0, "end")
            entries[1].insert(0, "0")
            button.invoke()
            np.testing.assert_array_equal(electric.lines[0].get_ydata(), original[0])
            np.testing.assert_array_equal(magnetic.lines[0].get_ydata(), original[1])
        finally:
            root.update_idletasks()
            root.destroy()

    def test_apply_custom_grid_editing_scene_and_run(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            for variable, value in zip(editor.grid_extents, ("0.24", "0.16", "0.18")):
                variable.set(value)
            for variable, value in zip(editor.grid_spacing, ("0.02", "0.02", "0.03")):
                variable.set(value)
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.start()
                error.assert_called_once()
            editor.apply_grid_button.invoke()
            grid = fdtd_ui.Grid((12, 8, 6), (0.02, 0.02, 0.03))
            self.assertEqual(editor.grid, grid)
            self.assertIn("12 x 8 x 6", editor.grid_summary.get())
            root.update()
            left, top, width, height = editor.bounds()
            self.assertAlmostEqual(width / height, 1.5)
            editor.view_z.set("0.07")
            for plane, value in (("xy", "0.07"), ("xz", "0.05"), ("yz", "0.07")):
                editor.slice_positions[plane].set(value)
            editor.tool.set("Source")
            editor.values["z0"].set("0.06")
            editor.canvas.event_generate("<ButtonPress-1>", x=int(left + width / 2), y=int(top + height / 2))
            editor.canvas.event_generate("<ButtonRelease-1>", x=int(left + width / 2), y=int(top + height / 2))
            self.assertEqual(len(editor.objects), 1)
            source = editor.objects[0][1]
            self.assertAlmostEqual(source.position[0], 0.12, delta=0.001)
            self.assertAlmostEqual(source.position[1], 0.08, delta=0.001)
            editor.objects.append(("Detector", Point((0.14, 0.08, 0.06), "Ex")))
            editor.steps.set("8")
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "custom.json"
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(path)):
                    editor.save_scene()
                self.assertTrue(path.exists())
                editor.grid_extents[0].set("0.1")
                with patch("fdtd_ui.messagebox.showerror") as error:
                    editor.apply_grid_button.invoke()
                    error.assert_called_once()
                self.assertEqual(editor.grid, grid)
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(path)):
                    editor.open_scene()
                self.assertEqual(editor.grid, grid)
                self.assertEqual(editor.grid_extents[0].get(), str(grid.size[0]))
                with patch.object(fdtd_ui, "show_slice_data"):
                    editor.start()
                    deadline = time.monotonic() + 30
                    while editor.worker and editor.worker.is_alive() and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.02)
                    editor.poll()
                self.assertEqual(editor.status.get(), "Simulation complete.")
                np.testing.assert_array_equal(editor.slice_data["spacing"], grid.spacing)
            editor.mode.set("PCB")
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.on_base(None)
                error.assert_called_once()
            self.assertEqual(editor.mode.get(), "Empty")
            for variable, value in zip(editor.grid_extents, ("20", "20", "15")):
                variable.set(value)
            editor.apply_grid_button.invoke()
            self.assertEqual(editor.grid.shape, (1000, 1000, 500))
            old_worker = editor.worker
            with patch("fdtd_ui.messagebox.askyesno", return_value=False) as confirm:
                editor.start()
                confirm.assert_called_once()
            self.assertIs(editor.worker, old_worker)
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_assign_material_presets_custom_and_round_trip(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            block = MaterialBlock((0.02, 0.02, 0.02), (0.06, 0.06, 0.06), 4, 1, 0)
            point = Point((0.02, 0.02, 0.02), "Ex")
            editor.objects = [("Block", block), ("Source", point)]
            editor.update_list()
            root.update()
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.assign_material_button.invoke()
                error.assert_called_once()
            editor.listbox.selection_set(0)
            editor.listbox.event_generate("<<ListboxSelect>>")
            root.update()
            editor.values["x0"].set("not a coordinate")
            for name, properties in fdtd_ui.MATERIAL_PRESETS.items():
                with self.subTest(material=name):
                    editor.material_choice.set(name)
                    editor.material_menu.event_generate("<<ComboboxSelected>>")
                    self.assertEqual(editor.objects[0][1].lower, block.lower)
                    editor.assign_material_button.invoke()
                    assigned = editor.objects[0][1]
                    self.assertEqual((assigned.lower, assigned.upper), (block.lower, block.upper))
                    self.assertEqual((assigned.epsilon_r, assigned.mu_r, assigned.conductivity), properties)
                    sim = FDTD(None, None, (10, 10, 10), blocks=(assigned,), sources=())
                    idx = (sim.pml + 3,) * 3
                    np.testing.assert_allclose(
                        [sim.material[0][idx] / EPSILON0, sim.material[1][idx] / MU0,
                         sim.material[2][idx]], properties, rtol=1e-6)
                    editor.set_form(assigned)
                    self.assertEqual(editor.material_choice.get(), name)
            editor.values["epsilon_r"].set("9")
            editor.values["mu_r"].set("1.2")
            editor.values["conductivity"].set("0.04")
            self.assertEqual(editor.material_choice.get(), "Custom")
            editor.assign_material_button.invoke()
            custom = editor.objects[0][1]
            self.assertEqual((custom.epsilon_r, custom.mu_r, custom.conductivity), (9, 1.2, 0.04))
            settings = editor.settings()
            document = fdtd_ui.scene_data("Empty", editor.objects, 20, 0.25, settings)
            _, objects, _, _, _, _ = fdtd_ui.parse_scene(json.loads(json.dumps(document)))
            self.assertEqual(objects, editor.objects)
            sim = FDTD(None, None, (10, 10, 10), blocks=(custom,), sources=())
            idx = (sim.pml + 3,) * 3
            self.assertAlmostEqual(float(sim.material[0][idx]) / EPSILON0, 9, places=5)
            self.assertAlmostEqual(float(sim.material[1][idx]) / MU0, 1.2, places=5)
            self.assertAlmostEqual(float(sim.material[2][idx]), 0.04, places=6)

            editor.values["conductivity"].set("-1")
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.assign_material_button.invoke()
                error.assert_called_once()
            self.assertEqual(editor.objects[0][1], custom)
            editor.listbox.selection_clear(0, "end")
            editor.listbox.selection_set(1)
            editor.listbox.event_generate("<<ListboxSelect>>")
            root.update()
            with patch("fdtd_ui.messagebox.showerror") as error:
                editor.assign_material_button.invoke()
                error.assert_called_once()
            self.assertEqual(editor.objects[1][1], point)
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()

    def test_draw_edit_run_and_plot(self):
        root = tk.Tk()
        try:
            editor = fdtd_ui.Editor(root)
            root.update()
            canvas = editor.canvas
            left, top, width, height = editor.bounds()

            def click(x, y):
                px = int(left + x * width)
                py = int(top + (1 - y) * height)
                canvas.event_generate("<ButtonPress-1>", x=px, y=py)
                canvas.event_generate("<ButtonRelease-1>", x=px, y=py)
                root.update()

            editor.tool.set("Block")
            canvas.event_generate("<ButtonPress-1>", x=int(left+0.2*width), y=int(top+0.8*height))
            canvas.event_generate("<B1-Motion>", x=int(left+0.4*width), y=int(top+0.6*height))
            self.assertTrue(canvas.find_withtag("drag_preview"))
            canvas.event_generate("<ButtonRelease-1>", x=int(left+0.4*width), y=int(top+0.6*height))
            root.update()
            self.assertEqual(len(editor.objects), 1)
            editor.tool.set("Source")
            click(0.5, 0.5)
            editor.tool.set("Detector")
            editor.values["component"].set("Hz")
            click(0.55, 0.5)
            self.assertEqual([kind for kind, _ in editor.objects], ["Block", "Source", "Detector"])
            editor.values["z0"].set("0.3")
            editor.apply_selected()
            self.assertEqual(editor.objects[2][1].position[2], 0.3)
            editor.steps.set("8")
            with patch.object(fdtd_ui, "show_slice_data") as play:
                editor.start()
                deadline = time.monotonic() + 30
                while editor.worker and editor.worker.is_alive() and time.monotonic() < deadline:
                    root.update()
                    time.sleep(0.02)
                root.update()
                editor.poll()
                play.assert_called_once_with(editor.slice_data, block=False, autoplay=False)
            self.assertEqual(editor.status.get(), "Simulation complete.")
            plot = next(child for child in root.winfo_children()
                        if isinstance(child, tk.Toplevel) and child.title() == "Detector signals")
            plot.destroy()
            editor.plot_detector_button.invoke()
            root.update()
            self.assertTrue(any(isinstance(child, tk.Toplevel) and child.title() == "Detector signals"
                                for child in root.winfo_children()))
            self.assertIsNotNone(editor.slice_data)
            with tempfile.TemporaryDirectory() as directory:
                scene = Path(directory) / "scene.json"
                archive = Path(directory) / "slices.npz"
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(scene)):
                    editor.save_scene()
                self.assertTrue(scene.exists())
                original = editor.objects.copy()
                editor.objects.clear()
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(scene)):
                    editor.open_scene()
                self.assertEqual(editor.objects, original)
                scene.write_text('{"version": 1, "objects": []}', encoding="utf-8")
                with patch("fdtd_ui.filedialog.askopenfilename", return_value=str(scene)), \
                        patch("fdtd_ui.messagebox.showerror") as error:
                    editor.open_scene()
                    error.assert_called_once()
                self.assertEqual(editor.objects, original)
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(archive)):
                    editor.save_slices()
                with np.load(archive, allow_pickle=False) as data:
                    np.testing.assert_array_equal(data["slice_0"], editor.slice_data["slice_0"])
                    self.assertIn("epsilon_r_0", data.files)
                with patch("fdtd_ui.filedialog.asksaveasfilename", return_value=str(archive)), \
                        patch("fdtd_ui.messagebox.showerror") as error:
                    editor.save_slices()
                    error.assert_called_once()
        finally:
            for timer in root.tk.call("after", "info"):
                root.after_cancel(timer)
            root.destroy()


if __name__ == "__main__":
    unittest.main()
