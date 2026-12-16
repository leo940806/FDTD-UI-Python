import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fdtd import EPSILON0, FDTD, Point, SliceRecorder, material_overlay, play_slices, show_slice_data


FIELD_NAMES = (
    "ex", "exy", "exz", "ey", "eyx", "eyz", "ez", "ezx", "ezy",
    "hx", "hxy", "hxz", "hy", "hyx", "hyz", "hz", "hzx", "hzy",
)


def small_simulation():
    shape = (10, 9, 10)
    substrate = np.full(shape[:2], 255, dtype=np.uint8)
    substrate[1, 2] = 0
    layout = np.full((*shape[:2], 3), 255, dtype=np.uint8)
    layout[2, 3] = (255, 0, 0)
    layout[4, 5] = (255, 0, 0)
    layout[1, 6] = (0, 0, 255)
    return FDTD(substrate, layout, shape, pml_fraction=0.25)


def scalar_step(sim, fields, t):
    """Direct scalar translation of the MATLAB index ranges and equations."""
    nx, ny, nz = sim.nx, sim.ny, sim.nz
    dx, dy, dz = sim.dx, sim.dy, sim.dz
    (axe, bxe), (aye, bye), (aze, bze) = sim.e_coeff
    (axh, bxh), (ayh, byh), (azh, bzh) = sim.h_coeff
    ex, exy, exz = (fields[n] for n in ("ex", "exy", "exz"))
    ey, eyx, eyz = (fields[n] for n in ("ey", "eyx", "eyz"))
    ez, ezx, ezy = (fields[n] for n in ("ez", "ezx", "ezy"))
    hx, hxy, hxz = (fields[n] for n in ("hx", "hxy", "hxz"))
    hy, hyx, hyz = (fields[n] for n in ("hy", "hyx", "hyz"))
    hz, hzx, hzy = (fields[n] for n in ("hz", "hzx", "hzy"))

    for i in range(nx):
        for j in range(1, ny):
            for k in range(1, nz):
                q = (i, j, k)
                exy[q] = aye[q]*exy[q] + bye[q]*(hz[q]-hz[i, j-1, k])/dy
                exz[q] = aze[q]*exz[q] - bze[q]*(hy[q]-hy[i, j, k-1])/dz
                ex[q] = exy[q] + exz[q]
    for i in range(1, nx):
        for j in range(ny):
            for k in range(1, nz):
                q = (i, j, k)
                eyx[q] = axe[q]*eyx[q] - bxe[q]*(hz[q]-hz[i-1, j, k])/dx
                eyz[q] = aze[q]*eyz[q] + bze[q]*(hx[q]-hx[i, j, k-1])/dz
                ey[q] = eyx[q] + eyz[q]
    for i in range(1, nx):
        for j in range(1, ny):
            for k in range(nz):
                q = (i, j, k)
                ezx[q] = axe[q]*ezx[q] + bxe[q]*(hy[q]-hy[i-1, j, k])/dx
                ezy[q] = aye[q]*ezy[q] - bye[q]*(hx[q]-hx[i, j-1, k])/dy
                ez[q] = ezx[q] + ezy[q]
    amplitude = 10*math.exp(-0.5*((t-50)/(50/2.35482))**2)
    if t > 2:
        amplitude -= 10*math.exp(-0.5*((t-1-50)/(50/2.35482))**2)
    for i in sim.source_x:
        for j in sim.source_y:
            exy[i, j, sim.source_z] += amplitude / 2
            exz[i, j, sim.source_z] += amplitude / 2
            ex[i, j, sim.source_z] = exy[i, j, sim.source_z] + exz[i, j, sim.source_z]
    for i in range(1, nx):
        for j in range(ny):
            for k in range(nz):
                q = (i, j, k)
                hxy[q] = ayh[q]*hxy[q] - byh[q]*(ez[i, j+1, k]-ez[q])/dy
                hxz[q] = azh[q]*hxz[q] + bzh[q]*(ey[i, j, k+1]-ey[q])/dz
                hx[q] = hxy[q] + hxz[q]
    for i in range(nx):
        for j in range(1, ny):
            for k in range(nz):
                q = (i, j, k)
                hyx[q] = axh[q]*hyx[q] + bxh[q]*(ez[i+1, j, k]-ez[q])/dx
                hyz[q] = azh[q]*hyz[q] - bzh[q]*(ex[i, j, k+1]-ex[q])/dz
                hy[q] = hyx[q] + hyz[q]
    for i in range(nx):
        for j in range(ny):
            for k in range(1, nz):
                q = (i, j, k)
                hzx[q] = axh[q]*hzx[q] - bxh[q]*(ey[i+1, j, k]-ey[q])/dx
                hzy[q] = ayh[q]*hzy[q] + byh[q]*(ex[i, j+1, k]-ex[q])/dy
                hz[q] = hzx[q] + hzy[q]


class FDTDTests(unittest.TestCase):
    def test_soft_source_adds_to_both_split_fields_and_preserves_returning_field(self):
        for component, splits in (("Ex", ("exy", "exz")), ("Ey", ("eyx", "eyz")),
                                  ("Ez", ("ezx", "ezy")), ("Hx", ("hxy", "hxz")),
                                  ("Hy", ("hyx", "hyz")), ("Hz", ("hzx", "hzy"))):
            point = Point((0.025, 0.025, 0.025), component)
            source = FDTD(None, None, (10, 10, 10), sources=(point,))
            control = FDTD(None, None, (10, 10, 10), sources=())
            _, index = source.point_index(point)
            for sim in (source, control):
                getattr(sim, splits[0])[index] = 2
                getattr(sim, splits[1])[index] = 3
                getattr(sim, component.lower())[index] = 5
            source.step(2)
            control.step(2)
            amplitude = 10 * math.exp(-0.5 * ((2 - 50) / (50 / 2.35482)) ** 2)
            for split in splits:
                self.assertAlmostEqual(float(getattr(source, split)[index] - getattr(control, split)[index]),
                                       amplitude / 2, places=5)
            self.assertAlmostEqual(float(getattr(source, component.lower())[index]
                                         - getattr(control, component.lower())[index]), amplitude, places=5)
            self.assertAlmostEqual(float(getattr(source, component.lower())[index]),
                                   float(getattr(source, splits[0])[index] + getattr(source, splits[1])[index]),
                                   places=6)

    def test_parallel_updates_match_sequential_fields_and_sources(self):
        sources = tuple(Point((0.025 + i * 0.01, 0.025, 0.025), component)
                        for i, component in enumerate(("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")))
        for factory in (small_simulation,
                        lambda: FDTD(None, None, (10, 9, 10), (0.01, 0.02, 0.03), sources=sources)):
            sequential, parallel = factory(), factory()
            rng = np.random.default_rng(42)
            for name in FIELD_NAMES:
                field = getattr(sequential, name)
                field[:] = rng.normal(scale=0.01, size=field.shape).astype(np.float32)
                getattr(parallel, name)[:] = field
            with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=4):
                with parallel.parallel_updates():
                    self.assertIsNotNone(parallel._executor)
                    for t in range(2, 8):
                        sequential.step(t)
                        parallel.step(t)
                        for name in FIELD_NAMES:
                            np.testing.assert_array_equal(getattr(parallel, name), getattr(sequential, name),
                                                          err_msg=f"{name}, step {t}")
            self.assertIsNone(parallel._executor)

    def test_parallel_worker_errors_propagate_and_shutdown(self):
        for workers in (3, 8):
            with self.subTest(workers=workers):
                sim = small_simulation()
                sim.exy.fill(np.finfo(np.float32).max)
                sim.e_coeff[1][0].fill(2)
                with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=8):
                    with self.assertRaises(FloatingPointError):
                        if workers == 3:
                            sim.run(3, progress=False)
                        else:
                            with sim.parallel_updates(workers), np.errstate(over="raise", invalid="raise", divide="raise"):
                                sim.step(2)
                self.assertIsNone(sim._executor)
                self.assertEqual(sim.time_index, 1)

    def test_partitioned_updates_match_sequential(self):
        sources = (Point((0.025, 0.025, 0.025), "Ex"), Point((0.045, 0.025, 0.025), "Hz"))
        for workers in (4, 8, 24):
            with self.subTest(workers=workers):
                sequential = FDTD(None, None, (10, 9, 10), (0.01, 0.02, 0.03), sources=sources)
                parallel = FDTD(None, None, (10, 9, 10), (0.01, 0.02, 0.03), sources=sources)
                rng = np.random.default_rng(42)
                for name in FIELD_NAMES:
                    field = getattr(sequential, name)
                    field[:] = rng.normal(scale=0.01, size=field.shape).astype(np.float32)
                    getattr(parallel, name)[:] = field
                with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=24):
                    with parallel.parallel_updates(workers):
                        self.assertEqual(parallel._executor._max_workers, workers)
                        for t in range(2, 8):
                            sequential.step(t)
                            parallel.step(t)
                            for name in FIELD_NAMES:
                                np.testing.assert_array_equal(getattr(parallel, name), getattr(sequential, name),
                                                              err_msg=f"{name}, step {t}")
                self.assertIsNone(parallel._executor)

    def test_parallel_worker_limit_and_small_grid(self):
        sim = small_simulation()
        for workers in (0, -1, True):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                with sim.parallel_updates(workers):
                    pass
        with sim.parallel_updates(8):
            self.assertIsNone(sim._executor)
        with patch("fdtd.PARALLEL_MIN_CELLS", 0), patch("fdtd.os.cpu_count", return_value=2):
            with sim.parallel_updates(8):
                self.assertEqual(sim._executor._max_workers, 2)
            with sim.parallel_updates(1):
                self.assertIsNone(sim._executor)

    def test_blue_via_matches_reflected_bitmap_and_saved_overlay(self):
        sim = small_simulation()
        p = sim.pml
        z = sim.nz // 2
        via = (p + sim.nx_inner - 1 - 1, p + sim.ny_inner - 1 - 6, z)
        unreflected = (p + 1, p + 6, z)
        epsilon, _, conductivity = sim.material
        self.assertEqual(conductivity[via], np.float32(5.8001e7))
        self.assertNotEqual(conductivity[unreflected], np.float32(5.8001e7))
        self.assertEqual(epsilon[via], np.float32(EPSILON0))
        self.assertLess(float(sim.e_coeff[0][0][via]), 0)
        self.assertEqual(float(sim.e_coeff[0][0][unreflected]), 1.0)

        recorder = SliceRecorder(sim, "Ez", ["xy"], [z + 1])
        sim.run(3, progress=False, recorder=recorder)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "via.npz"
            recorder.save(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(archive["conductivity_0"][via[:2]], conductivity[via])
                self.assertNotEqual(archive["conductivity_0"][unreflected[:2]], np.float32(5.8001e7))
                rgba = material_overlay(archive["epsilon_r_0"], archive["conductivity_0"],
                                        float(archive["max_epsilon_r"]), float(archive["max_conductivity"]))
                self.assertEqual(float(rgba[via[:2]][2]), 1.0)
                self.assertEqual(float(rgba[unreflected[:2]][3]), 0.0)

    def test_padded_material_and_source_mapping(self):
        sim = small_simulation()
        p = sim.pml
        epsilon, _, sigma = sim.material
        self.assertEqual(p, 1)
        outside = np.ones(sigma.shape, dtype=bool)
        outside[p:-p, p:-p, p:-p] = False
        self.assertTrue(np.all(sigma[outside] == 0))
        self.assertTrue(np.all(epsilon[outside] == np.float32(EPSILON0)))
        center = sim.nz // 2
        self.assertAlmostEqual(float(epsilon[p+10-1-1, p+9-2-1, center]), 4.2*EPSILON0, delta=1e-17)
        self.assertEqual(float(sigma[p+10-1-1, p+9-6-1, center]), np.float32(5.8001e7))
        self.assertEqual(set(sim.source_x), {p+10-2-1, p+10-4-1})
        self.assertEqual(set(sim.source_y), {p+9-3-1, p+9-5-1})
        for axis, profile in enumerate(sim.pml_sigma):
            np.testing.assert_array_equal(np.take(profile, 0, axis), np.take(profile, -1, axis))
            self.assertTrue(np.all(np.take(profile, p, axis) == 0))

    def test_vector_updates_match_scalar_reference(self):
        sim = small_simulation()
        rng = np.random.default_rng(42)
        for name in FIELD_NAMES:
            field = getattr(sim, name)
            field[:] = rng.normal(size=field.shape).astype(np.float32)
        reference = {name: getattr(sim, name).copy() for name in FIELD_NAMES}
        for t in (2, 3):
            scalar_step(sim, reference, t)
            sim.step(t)
            for name in FIELD_NAMES:
                np.testing.assert_allclose(getattr(sim, name), reference[name], rtol=2e-5, atol=2e-5, err_msg=name)

    def test_history_has_matlab_time_endpoints(self):
        sim = small_simulation()
        history = sim.run(20, progress=False)
        self.assertEqual(history.shape, (20,))
        self.assertEqual(history[0], 0)
        self.assertEqual(history[-1], 0)
        self.assertTrue(np.all(np.isfinite(history)))
        manual = small_simulation()
        for t in range(2, 20):
            manual.step(t)
            self.assertEqual(history[t-1], manual.ez[manual.probe])
        self.assertTrue(np.any(history != 0))
        with self.assertRaises(ValueError):
            sim.run(20, progress=False)
        with self.assertRaises(ValueError):
            manual.step(21)
        with self.assertRaises(ValueError):
            small_simulation().run(2, progress=False)

    def test_slices_match_each_plane_and_saved_samples(self):
        sim = small_simulation()
        # Include the source in each cut so frame values are not all zero.
        indices = [sim.source_z + 1, int(sim.source_y[0]) + 1, int(sim.source_x[0]) + 1]
        recorder = SliceRecorder(sim, "Ex", ["xy", "xz", "yz"], indices, interval=5)
        history = sim.run(13, progress=False, recorder=recorder)
        self.assertEqual(recorder.times, [1, 6, 11])
        manual = small_simulation()
        expected = [[], [], []]
        for t in range(1, 12):
            if t > 1:
                manual.step(t)
            if t in recorder.times:
                expected[0].append(manual.ex[:, :, indices[0]-1].copy())
                expected[1].append(manual.ex[:, indices[1]-1, :].copy())
                expected[2].append(manual.ex[indices[2]-1, :, :].copy())
        self.assertTrue(np.any(expected[0][-1]))
        for frames, reference in zip(recorder.frames, expected):
            np.testing.assert_array_equal(frames, reference)
        np.testing.assert_array_equal(history, small_simulation().run(13, progress=False))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slices.npz"
            recorder.save(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(str(archive["field"]), "ex")
                np.testing.assert_array_equal(archive["planes"], ["xy", "xz", "yz"])
                np.testing.assert_array_equal(archive["indices"], indices)
                np.testing.assert_array_equal(archive["samples"], [1, 6, 11])
                for i, reference in enumerate(expected):
                    np.testing.assert_array_equal(archive[f"slice_{i}"], reference)
            with self.assertRaises(FileExistsError):
                recorder.save(path)

            os.environ["MPLBACKEND"] = "Agg"
            import matplotlib.pyplot as plt
            with patch("matplotlib.pyplot.show"), patch("matplotlib.animation.FuncAnimation") as animation:
                play_slices(path)
                callback = animation.call_args.args[1]
                images = callback(2)
                for image, reference in zip(images, expected):
                    np.testing.assert_array_equal(image.get_array(), reference[2].T)
                plt.close("all")

            from matplotlib.animation import FuncAnimation
            animations = []

            def create_animation(*args, **kwargs):
                animation = FuncAnimation(*args, **kwargs)
                animations.append(animation)
                return animation

            def draw_frame():
                animations[0]._fig.canvas.draw()
                animations[0]._draw_next_frame(2, blit=False)

            with patch("matplotlib.animation.FuncAnimation", side_effect=create_animation), \
                    patch("matplotlib.pyplot.show", side_effect=draw_frame):
                play_slices(path)
                for ax, reference in zip(animations[0]._fig.axes[:3], expected):
                    np.testing.assert_array_equal(ax.images[0].get_array(), reference[2].T)
                plt.close("all")

    def test_playback_seek_pause_and_resume(self):
        sim = small_simulation()
        recorder = SliceRecorder(sim, "Ex", ["xy", "xz"],
                                 [sim.source_z + 1, int(sim.source_y[0]) + 1], 2)
        sim.run(8, progress=False, recorder=recorder)
        data = recorder.archive_data()
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib.pyplot as plt
        from matplotlib.backend_bases import MouseEvent

        with patch("matplotlib.pyplot.show"):
            show_slice_data(data, block=False, autoplay=False)
            fig = plt.gcf()
            slider = fig._fdtd_time_slider
            button = fig._fdtd_play_button
            animation = fig._fdtd_animation
            self.assertEqual(button.label.get_text(), "Play")
            slider.set_val(1)
            for i, ax in enumerate(fig.axes[:2]):
                np.testing.assert_array_equal(ax.images[0].get_array(), data[f"slice_{i}"][1].T)
            self.assertIn(f"Sample {data['samples'][1]}", fig._suptitle.get_text())
            self.assertIn("ns", slider.valtext.get_text())

            def click_button():
                x, y = button.ax.transAxes.transform((0.5, 0.5))
                for name in ("button_press_event", "button_release_event"):
                    fig.canvas.callbacks.process(name, MouseEvent(name, fig.canvas, x, y, button=1))

            with patch.object(animation.event_source, "start") as start, \
                    patch.object(animation.event_source, "stop") as stop:
                click_button()
                start.assert_called_once()
                self.assertEqual(button.label.get_text(), "Pause")
                next_frame = next(animation.new_frame_seq())
                self.assertEqual(next_frame, 2)
                animation._draw_next_frame(next_frame, blit=False)
                self.assertEqual(slider.val, 2)
                np.testing.assert_array_equal(fig.axes[0].images[0].get_array(), data["slice_0"][2].T)
                slider.set_val(0)
                stop.assert_called()
                self.assertEqual(button.label.get_text(), "Play")
            plt.close("all")

    def test_playback_single_frame_disables_controls(self):
        sim = small_simulation()
        recorder = SliceRecorder(sim, "Ez", ["xy"], [sim.nz // 2], 10)
        sim.run(3, progress=False, recorder=recorder)
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib.pyplot as plt

        with patch("matplotlib.pyplot.show"):
            show_slice_data(recorder.archive_data(), block=False)
            fig = plt.gcf()
            self.assertFalse(fig._fdtd_time_slider.active)
            self.assertFalse(fig._fdtd_play_button.active)
            self.assertEqual(fig._fdtd_play_button.label.get_text(), "Play")
            plt.close("all")

    def test_playback_color_limits_are_independent_and_validated(self):
        sim = small_simulation()
        recorder = SliceRecorder(sim, "Ex", ["xy", "xz"],
                                 [sim.source_z + 1, int(sim.source_y[0]) + 1])
        sim.run(13, progress=False, recorder=recorder)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slices.npz"
            recorder.save(path)
            os.environ["MPLBACKEND"] = "Agg"
            import matplotlib.pyplot as plt
            from matplotlib.backend_bases import MouseEvent

            with patch("matplotlib.pyplot.show"), patch("matplotlib.animation.FuncAnimation") as animation:
                play_slices(path)
                fig = plt.gcf()
                images = [ax.images[0] for ax in fig.axes[:2]]
                controls = getattr(fig, "_fdtd_color_controls")
                vmin, vmax, button, status = controls[0]
                other_limits = images[1].get_clim()

                vmin.set_val("-0.5")
                vmax.set_val("0.75")
                self.assertEqual(images[0].get_clim(), (-0.5, 0.75))
                self.assertEqual(images[1].get_clim(), other_limits)
                animation.call_args.args[1](2)
                self.assertEqual(images[0].get_clim(), (-0.5, 0.75))

                for invalid in ("not-a-number", "nan", "inf", "0.75", "1"):
                    vmin.set_val(invalid)
                    self.assertTrue(status.get_text())
                    self.assertEqual(images[0].get_clim(), (-0.5, 0.75))
                    self.assertEqual(images[1].get_clim(), other_limits)

                vmin.set_val("-0.25")
                self.assertEqual(images[0].get_clim(), (-0.25, 0.75))
                self.assertEqual(status.get_text(), "")
                status.set_text("pending")
                x, y = button.ax.transAxes.transform((0.5, 0.5))
                for name in ("button_press_event", "button_release_event"):
                    event = MouseEvent(name, fig.canvas, x, y, button=1)
                    fig.canvas.callbacks.process(name, event)
                self.assertEqual(status.get_text(), "")
                plt.close("all")

    def test_material_slices_match_geometry_and_staggered_boundaries(self):
        sim = small_simulation()
        # Ex has an extra y and z boundary sample; both must be vacuum.
        planes = ["xy", "xz", "yz", "xy", "xz"]
        indices = [sim.nz // 2, sim.ny // 2, sim.nx // 2, sim.ex.shape[2], sim.ex.shape[1]]
        recorder = SliceRecorder(sim, "Ex", planes, indices)
        sim.run(3, progress=False, recorder=recorder)
        epsilon, _, conductivity = sim.material
        expected_eps = np.pad(epsilon / EPSILON0, ((0, 0), (0, 1), (0, 1)), constant_values=1)
        expected_sigma = np.pad(conductivity, ((0, 0), (0, 1), (0, 1)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slices.npz"
            recorder.save(path)
            with np.load(path, allow_pickle=False) as archive:
                    selectors = [
                        (slice(None), slice(None), indices[0]-1),
                        (slice(None), indices[1]-1, slice(None)),
                        (indices[2]-1, slice(None), slice(None)),
                        (slice(None), slice(None), indices[3]-1),
                        (slice(None), indices[4]-1, slice(None)),
                    ]
                    for i, selector in enumerate(selectors):
                        np.testing.assert_array_equal(archive[f"epsilon_r_{i}"], expected_eps[selector])
                        np.testing.assert_array_equal(archive[f"conductivity_{i}"], expected_sigma[selector])
                        self.assertEqual(archive[f"epsilon_r_{i}"].shape, archive[f"slice_{i}"].shape[1:])
                    self.assertTrue(np.all(archive["epsilon_r_3"] == 1))
                    self.assertTrue(np.all(archive["conductivity_4"] == 0))

    def test_material_colors_and_opacity_control(self):
        eps = np.array([[1.0, 4.2, 1.0, 2.6]], dtype=np.float32)
        sigma = np.array([[0, 0, 5.8001e7, 5.8001e7]], dtype=np.float32)
        rgba = material_overlay(eps, sigma, 4.2, 5.8001e7)
        np.testing.assert_allclose(rgba[0, 0], [0, 0, 0, 0])
        np.testing.assert_allclose(rgba[0, 1], [1, 0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(rgba[0, 2], [0, 0, 1, 1], atol=1e-6)
        self.assertGreater(rgba[0, 3, 0], 0)
        self.assertGreater(rgba[0, 3, 2], 0)

        sim = small_simulation()
        recorder = SliceRecorder(sim, "Ez", ["xy", "xz"], [sim.nz // 2, sim.ny // 2])
        sim.run(3, progress=False, recorder=recorder)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "slices.npz"
            recorder.save(path)
            os.environ["MPLBACKEND"] = "Agg"
            import matplotlib.pyplot as plt
            with patch("matplotlib.pyplot.show"), patch("matplotlib.animation.FuncAnimation") as animation:
                    play_slices(path)
                    fig = plt.gcf()
                    axes = fig.axes[:2]
                    self.assertTrue(all(ax.images[0].get_cmap().name == "gray" for ax in axes))
                    self.assertTrue(all(ax.images[1].get_alpha() == 0.45 for ax in axes))
                    slider = getattr(fig, "_fdtd_opacity_slider")

                    def pixel(x, y):
                        fig.canvas.draw()
                        px, py = axes[0].transData.transform((x, y))
                        pixels = np.asarray(fig.canvas.buffer_rgba())
                        return pixels[pixels.shape[0] - 1 - int(py), int(px), :3].copy()

                    # The reflected substrate pixel is dielectric; (1, 1) is vacuum.
                    material_xy = (sim.pml + sim.nx_inner - 1, sim.pml + sim.ny_inner - 2)
                    slider.set_val(0)
                    self.assertTrue(all(ax.images[1].get_alpha() == 0 for ax in axes))
                    no_overlay = pixel(*material_xy)
                    vacuum = pixel(1, 1)
                    slider.set_val(0.45)
                    partial_overlay = pixel(*material_xy)
                    slider.set_val(1)
                    full_overlay = pixel(*material_xy)
                    np.testing.assert_array_equal(pixel(1, 1), vacuum)
                    self.assertGreater(int(partial_overlay[0]), int(no_overlay[0]))
                    self.assertLess(int(partial_overlay[0]), int(full_overlay[0]))
                    self.assertLess(int(partial_overlay[1]), int(no_overlay[1]))
                    self.assertGreater(int(partial_overlay[1]), int(full_overlay[1]))
                    slider.set_val(0.7)
                    self.assertTrue(all(ax.images[1].get_alpha() == 0.7 for ax in axes))
                    original_overlay = axes[0].images[1].get_array().copy()
                    animation.call_args.args[1](0)
                    np.testing.assert_array_equal(axes[0].images[1].get_array(), original_overlay)
                    plt.close("all")

    def test_legacy_recording_warns_and_remains_playable(self):
        sim = small_simulation()
        recorder = SliceRecorder(sim, "Ez", ["xy"], [sim.nz // 2])
        sim.run(3, progress=False, recorder=recorder)
        with tempfile.TemporaryDirectory() as directory:
            full = Path(directory) / "full.npz"
            legacy = Path(directory) / "legacy.npz"
            incomplete = Path(directory) / "incomplete.npz"
            recorder.save(full)
            with np.load(full, allow_pickle=False) as archive:
                    old_data = {key: archive[key] for key in archive.files
                                if not key.startswith(("epsilon_r_", "conductivity_", "max_"))}
                    incomplete_data = dict(old_data, max_epsilon_r=archive["max_epsilon_r"])
                    np.savez(legacy, **old_data)
                    np.savez(incomplete, **incomplete_data)
            os.environ["MPLBACKEND"] = "Agg"
            import matplotlib.pyplot as plt
            with patch("matplotlib.pyplot.show"), patch("matplotlib.animation.FuncAnimation"):
                    with self.assertWarnsRegex(UserWarning, "no material data"):
                        play_slices(legacy)
                    self.assertEqual(len(plt.gcf().axes[0].images), 1)
                    self.assertEqual(plt.gcf().axes[0].images[0].get_cmap().name, "RdBu_r")
                    plt.close("all")
                    with self.assertRaisesRegex(ValueError, "incomplete material data"):
                        play_slices(incomplete)

    def test_invalid_slice_options(self):
        sim = small_simulation()
        for field, planes, indices, interval in [
            ("invalid", ["xy"], [1], 5),
            ("Ez", ["bad"], [1], 5),
            ("Ez", ["xy"], [0], 5),
            ("Ez", ["xy"], [sim.ez.shape[2] + 1], 5),
            ("Ez", ["xy", "xz"], [1], 5),
            ("Ez", ["xy"], [1], 0),
        ]:
            with self.subTest(field=field, planes=planes, indices=indices, interval=interval):
                with self.assertRaises(ValueError):
                    SliceRecorder(sim, field, planes, indices, interval)
        recorder = SliceRecorder(sim, "Ez", ["xy"], [1])
        with self.assertRaises(ValueError):
            small_simulation().run(5, progress=False, recorder=recorder)

    def test_cli_saves_requested_slice(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "saved.npz"
            script = Path(__file__).with_name("fdtd.py")
            result = subprocess.run(
                [sys.executable, str(script), "-field", "Ez", "-plane", "xy",
                 "-slices", "30", "--steps", "7", "--no-plot", "--save-slices", str(path)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("Saved 2 slice frames", result.stdout)
            with np.load(path, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["samples"], [1, 6])
                self.assertEqual(archive["slice_0"].shape, (2, 111, 111))
                np.testing.assert_array_equal(archive["indices"], [30])


if __name__ == "__main__":
    unittest.main()
