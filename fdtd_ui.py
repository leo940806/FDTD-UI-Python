"""Desktop FDTD editor. Run with ``python fdtd_ui.py``.

Draw XY rectangles or circles, set their z bounds and material properties, and place
multiple point sources and detectors. Coordinates are physical metres in the
unpadded domain. Points map to the containing cell; blocks include cell centres
in their half-open bounds. Later blocks override earlier blocks and PCB material.
Choose Empty or PCB, then select Block and drag in the XY view, or select Circle
and click its centre and radius. Choose Source, Detector, or Source & Detector
and click to place points. The property panel sets z and field
components; select an object in the list to edit or delete it. Update view z to
inspect a different XY cross-section. Open 3D View to inspect the ideal scene
geometry; drawing and editing remain in the XY view. Run plots each detector in a new window.
Detector plots show signed field values. Their time-gain controls multiply
samples after the selected start time by 10**(rate * elapsed_ns / 20), where
rate is in dB/ns. A zero rate restores the original signal. This display-only
gain is an adjustable compensation, not a physical propagation model.
Select a block, choose a material preset and press Assign Material. Custom uses
the entered relative permittivity, relative permeability and conductivity.
Presets are illustrative, nondispersive values, not measured material models:
water uses a low-frequency freshwater approximation; concrete depends strongly
on moisture; iron's permeability is a nonmagnetic placeholder. FR4 conductivity
matches the PCB solver's 3.5 GHz loss-tangent approximation. Metal skin depths
may be much smaller than the grid.
Saved scenes store the actual material properties, not preset names.
Choose an animation field and XY/XZ/YZ coordinates, then Run. The resulting
animation uses the selected scene; Save Slices writes a replayable NPZ file.
The animation opens paused; drag its time slider or press Play.
Play Last and Save Slices use the last completed run, even after scene edits.
Plot Detector reopens the detector plot from the last completed run.
GPR Scan moves a colocated source/detector and updates a live target-minus-background radargram.
Recordings remain in memory until saved and can be reopened with
``python fdtd.py --play <file.npz>``.
Save Scene and Open Scene store and restore geometry and run settings as JSON.
PCB scenes refer to the bitmap files in waveguide_PCB; the files are not embedded.
Set the zero-based domain maxima and spacings in metres, then Apply Grid.
Each maximum must be an integer multiple of its spacing. PML is added outside
the domain. PCB mode requires the original 100 x 100 x 50, 0.01 m grid.
Scenes use current solver defaults, including Courant factor 0.8 and PML profile;
these defaults are not stored in the scene JSON.
All sources add successive changes of a Gaussian (10, centre 50, FWHM 50 steps).
Field components use the existing solver's indexed, staggered-grid convention.
"""

from __future__ import annotations

import math
import hashlib
import json
import queue
import threading
import tkinter as tk
import traceback
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from fdtd import (BITMAP_DIR, COURANT, EPSILON0, SOURCE_MODEL, FDTD, MaterialBlock, MaterialCircle, Point,
                  SliceRecorder, cell_index, read_bitmap, show_slice_data)
from gpr import run_scan, scan_points


SHAPE = (100, 100, 50)
SPACING = (0.01, 0.01, 0.01)
MATERIAL_PRESETS = {
    "Air": (1.0, 1.0, 0.0),
    "Water": (80.0, 1.0, 0.005),
    "Concrete": (6.0, 1.0, 0.01),
    "FR4": (4.2, 1.0, 2 * math.pi * 3.5e9 * 4.2 * EPSILON0 * 0.02),
    "Copper": (1.0, 0.999994, 5.8001e7),
    "Iron": (1.0, 1.0, 1.0e7),
}
MATERIAL_FIELDS = ("epsilon_r", "mu_r", "conductivity")


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int, int] = SHAPE
    spacing: tuple[float, float, float] = SPACING

    @property
    def size(self) -> tuple[float, float, float]:
        return tuple(n * d for n, d in zip(self.shape, self.spacing))


def grid_from_extents(extents: tuple[float, ...], spacing: tuple[float, ...]) -> Grid:
    if len(extents) != 3 or len(spacing) != 3:
        raise ValueError("Grid needs three extents and three spacings.")
    counts = []
    for axis, extent, step in zip("XYZ", extents, spacing):
        if not math.isfinite(extent) or not math.isfinite(step) or extent <= 0 or step <= 0:
            raise ValueError(f"{axis} extent and spacing must be finite and positive.")
        ratio = extent / step
        if not math.isfinite(ratio) or ratio > 2**31 - 1:
            raise ValueError(f"{axis} has too many grid cells.")
        count = round(ratio)
        if count < 4:
            raise ValueError(f"{axis} needs at least 4 cells for the PML.")
        if not math.isclose(ratio, count, rel_tol=0.0, abs_tol=1e-8):
            raise ValueError(f"{axis} extent must be an integer multiple of its spacing.")
        counts.append(count)
    return Grid((counts[0], counts[1], counts[2]), (spacing[0], spacing[1], spacing[2]))


def validate_mode_grid(mode: str, grid: Grid) -> None:
    if mode not in ("Empty", "PCB"):
        raise ValueError("Choose Empty or PCB geometry.")
    if mode == "PCB" and grid != Grid():
        raise ValueError("PCB mode requires the default 100 x 100 x 50 grid with 0.01 m spacing.")


@dataclass(frozen=True)
class SliceSettings:
    field: str
    planes: tuple[str, ...]
    positions: tuple[float, ...]
    interval: int


def validate_point(point: Point, grid: Grid = Grid()) -> None:
    if len(point.position) != 3 or not all(math.isfinite(v) and 0 <= v < size
                                            for v, size in zip(point.position, grid.size)):
        raise ValueError("Point coordinates must be finite and inside the physical domain.")
    if point.component not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        raise ValueError("Choose a valid field component.")


def validate_block(block: MaterialBlock | MaterialCircle, grid: Grid = Grid()) -> None:
    if isinstance(block, MaterialCircle):
        if len(block.center) != 2 or not math.isfinite(block.radius) or block.radius <= 0:
            raise ValueError("Circle requires a finite positive radius and two centre coordinates.")
    if len(block.lower) != 3 or len(block.upper) != 3:
        raise ValueError("Block bounds must have three coordinates.")
    if not all(math.isfinite(v) for v in (*block.lower, *block.upper, block.epsilon_r,
                                          block.mu_r, block.conductivity)):
        raise ValueError("Block bounds and material properties must be finite.")
    if not all(0 <= a < b <= size for a, b, size in zip(block.lower, block.upper, grid.size)):
        raise ValueError("Block lower bounds must be below upper bounds within the domain.")
    for axis, (a, b, n, d) in enumerate(zip(block.lower, block.upper, grid.shape, grid.spacing)):
        first = max(0, math.floor(a / d - 0.5))
        if not any(a <= (i + 0.5) * d and
                   ((i + 0.5) * d <= b if isinstance(block, MaterialCircle) and axis < 2
                    else (i + 0.5) * d < b) for i in (first, first + 1) if i < n):
            raise ValueError("Block must contain at least one cell centre in each dimension.")
    if isinstance(block, MaterialCircle):
        nearest = [min(n - 1, max(0, round(c / d - 0.5)))
                   for c, n, d in zip(block.center, grid.shape, grid.spacing)]
        if math.hypot(*((i + 0.5) * d - c for i, d, c in zip(nearest, grid.spacing, block.center))) > block.radius:
            raise ValueError("Circle must contain at least one XY cell centre.")
    if block.epsilon_r <= 0 or block.mu_r <= 0 or block.epsilon_r * block.mu_r < COURANT**2:
        raise ValueError("Require positive epsilon_r and mu_r with epsilon_r * mu_r >= 0.64 for the timestep.")
    if block.conductivity < 0:
        raise ValueError("Conductivity cannot be negative.")


def validate_slices(settings: SliceSettings, grid: Grid = Grid()) -> None:
    if settings.field not in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"):
        raise ValueError("Choose a valid animation field.")
    if not settings.planes or len(settings.planes) != len(settings.positions):
        raise ValueError("Select at least one slice plane and position.")
    if len(set(settings.planes)) != len(settings.planes) or any(p not in ("xy", "xz", "yz") for p in settings.planes):
        raise ValueError("Slice planes must be unique and chosen from xy, xz, yz.")
    if not isinstance(settings.interval, int) or isinstance(settings.interval, bool) or settings.interval < 1:
        raise ValueError("Slice interval must be a positive integer.")
    for plane, position in zip(settings.planes, settings.positions):
        axis = {"xy": 2, "xz": 1, "yz": 0}[plane]
        cell_index(position, grid.shape[axis], grid.spacing[axis])


def scene_data(mode: str, objects: list[tuple[str, MaterialBlock | MaterialCircle | Point]], nt: int,
               view_z: float, slices: SliceSettings, grid: Grid = Grid()) -> dict:
    return {"version": 1, "mode": mode, "grid_shape": grid.shape, "spacing_m": grid.spacing,
            "time_samples": nt, "view_z_m": view_z, "animation": asdict(slices),
            "objects": [{"kind": kind, "properties": asdict(obj)} for kind, obj in objects]}


def parse_scene(data: object) -> tuple[str, list[tuple[str, MaterialBlock | MaterialCircle | Point]], int, float, SliceSettings, Grid]:
    try:
        if not isinstance(data, dict) or data["version"] != 1:
            raise ValueError("Unsupported scene format or version.")
        shape = data["grid_shape"]
        if (not isinstance(shape, (list, tuple)) or len(shape) != 3
                or any(not isinstance(n, int) or isinstance(n, bool) or n < 4 or n > 2**31 - 1 for n in shape)):
            raise ValueError("Scene grid shape must contain three valid integer cell counts.")
        spacing = tuple(float(v) for v in data["spacing_m"])
        if len(spacing) != 3 or any(not math.isfinite(v) or v <= 0 for v in spacing):
            raise ValueError("Scene spacing must contain three positive finite values.")
        grid = grid_from_extents(tuple(n * d for n, d in zip(shape, spacing)), spacing)
        mode = data["mode"]
        validate_mode_grid(mode, grid)
        nt = data["time_samples"]
        if not isinstance(nt, int) or isinstance(nt, bool) or nt < 3:
            raise ValueError("Time samples must be an integer of at least 3.")
        view_z = float(data["view_z_m"])
        cell_index(view_z, grid.shape[2], grid.spacing[2])
        animation = data["animation"]
        settings = SliceSettings(animation["field"], tuple(animation["planes"]),
                                 tuple(float(x) for x in animation["positions"]), animation["interval"])
        validate_slices(settings, grid)
        objects = []
        if not isinstance(data["objects"], list):
            raise ValueError("Scene objects must be a list.")
        for item in data["objects"]:
            kind, props = item["kind"], item["properties"]
            if kind == "Block":
                obj = MaterialBlock(tuple(float(v) for v in props["lower"]),
                                    tuple(float(v) for v in props["upper"]),
                                    float(props["epsilon_r"]), float(props["mu_r"]), float(props["conductivity"]))
                validate_block(obj, grid)
            elif kind == "Circle":
                obj = MaterialCircle(tuple(float(v) for v in props["center"]),
                                     float(props["radius"]), float(props["z0"]), float(props["z1"]),
                                     float(props["epsilon_r"]), float(props["mu_r"]), float(props["conductivity"]))
                validate_block(obj, grid)
            elif kind in ("Source", "Detector", "Source & Detector"):
                obj = Point(tuple(float(v) for v in props["position"]), props["component"])
                validate_point(obj, grid)
            else:
                raise ValueError("Invalid scene object type.")
            objects.append((kind, obj))
        return mode, objects, nt, view_z, settings, grid
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed scene: {exc}") from exc


def build_simulation(mode: str, blocks: tuple[MaterialBlock | MaterialCircle, ...],
                     sources: tuple[Point, ...], grid: Grid = Grid()) -> FDTD:
    validate_mode_grid(mode, grid)
    if mode == "PCB":
        substrate = read_bitmap(BITMAP_DIR / "substrate_100x100.bmp")
        layout = read_bitmap(BITMAP_DIR / "LP1_100x100.bmp")
    elif mode == "Empty":
        substrate = layout = None
    else:
        raise ValueError("Choose Empty or PCB geometry.")
    return FDTD(substrate, layout, grid.shape, grid.spacing, blocks=blocks, sources=sources)


def simulate(mode: str, blocks: tuple[MaterialBlock | MaterialCircle, ...], sources: tuple[Point, ...],
             detectors: tuple[Point, ...], nt: int, cancel: threading.Event,
             report, slices: SliceSettings | None = None, grid: Grid = Grid()
             ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray] | None]:
    if nt < 3:
        raise ValueError("Time samples must be at least 3.")
    if not sources or not detectors:
        raise ValueError("Place at least one source and one detector.")
    simulation = build_simulation(mode, blocks, sources, grid)
    positions = [simulation.point_index(point) for point in detectors]
    recorder = None
    if slices is not None:
        validate_slices(slices, grid)
        indices = []
        for plane, position in zip(slices.planes, slices.positions):
            axis = {"xy": 2, "xz": 1, "yz": 0}[plane]
            indices.append(simulation.pml + cell_index(position, grid.shape[axis], grid.spacing[axis]) + 1)
        recorder = SliceRecorder(simulation, slices.field, list(slices.planes), indices, slices.interval)
        recorder.capture(1)
    signal = np.zeros((len(detectors), nt - 1), dtype=np.float32)
    signal[:, 0] = [getattr(simulation, name)[index] for name, index in positions]
    with simulation.parallel_updates(), np.errstate(over="raise", invalid="raise", divide="raise"):
        for t in range(2, nt):
            if cancel.is_set():
                raise InterruptedError("Simulation cancelled.")
            simulation.step(t)
            signal[:, t - 1] = [getattr(simulation, name)[index] for name, index in positions]
            if recorder is not None and (t - 1) % recorder.interval == 0:
                recorder.capture(t)
            if t % max(1, (nt - 2) // 100) == 0 or t == nt - 1:
                report(t - 1, nt - 2)
    # This matches the time labels used by the original MATLAB script.
    if cancel.is_set():
        raise InterruptedError("Simulation cancelled.")
    return np.arange(1, nt, dtype=np.float64) * simulation.dt, signal, (
        recorder.archive_data() if recorder is not None else None
    )


def reference_metadata(mode: str, grid: Grid, sources: tuple[Point, ...],
                       detectors: tuple[Point, ...], nt: int) -> dict:
    bitmaps = {}
    if mode == "PCB":
        for name in ("substrate_100x100.bmp", "LP1_100x100.bmp"):
            bitmaps[name] = hashlib.sha256((BITMAP_DIR / name).read_bytes()).hexdigest()
    return {"version": 1, "source_model": SOURCE_MODEL, "courant": COURANT,
            "mode": mode, "grid_shape": list(grid.shape), "spacing_m": list(grid.spacing),
            "sources": [{"position": list(p.position), "component": p.component} for p in sources],
            "detectors": [{"position": list(p.position), "component": p.component} for p in detectors],
            "time_samples": nt,
            "pcb_sha256": bitmaps}


def load_reference(path: str) -> tuple[dict, np.ndarray, np.ndarray]:
    try:
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        metadata = data["metadata"]
        if not isinstance(metadata, dict) or metadata.get("version") != 1:
            raise ValueError("Unsupported reference format.")
        times = np.asarray(data["times_s"], dtype=np.float64)
        signals = np.asarray(data["signals"], dtype=np.float64)
        nt = metadata["time_samples"]
        detectors = metadata["detectors"]
        if (not isinstance(nt, int) or isinstance(nt, bool) or nt < 3
                or not isinstance(detectors, list) or not detectors
                or times.shape != (nt - 1,) or signals.shape != (len(detectors), nt - 1)
                or not np.all(np.isfinite(times)) or not np.all(np.isfinite(signals))
                or not np.all(np.diff(times) > 0)):
            raise ValueError("Invalid reference signal dimensions or values.")
        return metadata, times, signals
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"Malformed reference: {exc}") from exc


class Editor:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("FDTD geometry editor")
        root.geometry("1220x780")
        self.objects: list[tuple[str, MaterialBlock | MaterialCircle | Point]] = []
        self.selected: int | None = None
        self.drag_start: tuple[float, float] | None = None
        self.circle_center: tuple[float, float] | None = None
        self.pcb_material: tuple[np.ndarray, np.ndarray] | None = None
        self.preview_image: ImageTk.PhotoImage | None = None
        self.viewer_3d = None
        self.viewer_3d_state = None
        self.messages: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self.slice_data: dict[str, np.ndarray] | None = None
        self.last_detector_plot: tuple[np.ndarray, np.ndarray, tuple[Point, ...], bool] | None = None
        self.last_radargram = None
        self.live_radargram = None
        self.live_radargram_image = None
        self.live_radargram_colorbar = None
        self.live_radargram_style = tk.StringVar(value="Seismic")
        self.last_reference_data = None
        self.reference_data = None
        self.grid = Grid()
        self.grid_extents = [tk.StringVar(value=str(v)) for v in self.grid.size]
        self.grid_spacing = [tk.StringVar(value=str(v)) for v in self.grid.spacing]
        self.grid_summary = tk.StringVar()

        self.mode = tk.StringVar(value="Empty")
        self.tool = tk.StringVar(value="Select")
        self.tool.trace_add("write", self.tool_changed)
        self.view_z = tk.StringVar(value="0.25")
        self.steps = tk.StringVar(value="300")
        self.use_reference = tk.BooleanVar(value=False)
        self.reference_name = tk.StringVar(value="No reference selected")
        self.animation_field = tk.StringVar(value="Ez")
        self.slice_interval = tk.StringVar(value="5")
        self.slice_enabled = {p: tk.BooleanVar(value=True) for p in ("xy", "xz", "yz")}
        self.slice_positions = {p: tk.StringVar(value=v) for p, v in
                                (("xy", "0.25"), ("xz", "0.5"), ("yz", "0.5"))}
        self.status = tk.StringVar(value="Choose a tool, then click or drag on the XY view.")
        defaults = {
            "x0": "0.20", "y0": "0.20", "x1": "0.40", "y1": "0.40",
            "z0": "0.20", "z1": "0.30", "radius": "0.10", "epsilon_r": "4.2",
            "mu_r": "1", "conductivity": "0", "component": "Ex",
        }
        self.values = {name: tk.StringVar(value=value) for name, value in defaults.items()}
        self.material_choice = tk.StringVar(value="Custom")
        for name in MATERIAL_FIELDS:
            self.values[name].trace_add("write", self.material_edited)

        toolbar = ttk.Frame(root, padding=6)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Base:").pack(side="left")
        base = ttk.Combobox(toolbar, textvariable=self.mode, values=("Empty", "PCB"),
                            state="readonly", width=8)
        base.pack(side="left", padx=4)
        base.bind("<<ComboboxSelected>>", self.on_base)
        for name in ("Select", "Block", "Circle", "Source", "Detector", "Source & Detector"):
            ttk.Radiobutton(toolbar, text=name, variable=self.tool, value=name).pack(side="left", padx=4)
        ttk.Label(toolbar, text="View z (m):").pack(side="left", padx=(18, 3))
        view = ttk.Entry(toolbar, textvariable=self.view_z, width=8)
        view.pack(side="left")
        view.bind("<Return>", self.refresh_view)
        ttk.Button(toolbar, text="Update view", command=self.refresh_view).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Save Scene", command=self.save_scene).pack(side="left", padx=5)
        ttk.Button(toolbar, text="Open Scene", command=self.open_scene).pack(side="left")

        body = ttk.Frame(root, padding=6)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="both", expand=True)
        grid_panel = ttk.LabelFrame(left, text="Physical domain (metres; minimum = 0)", padding=4)
        grid_panel.pack(fill="x")
        ttk.Label(grid_panel, text="Axis").grid(row=0, column=0)
        for column, axis in enumerate("XYZ", 1):
            ttk.Label(grid_panel, text=axis).grid(row=0, column=column)
        ttk.Label(grid_panel, text="Maximum").grid(row=1, column=0, sticky="w")
        ttk.Label(grid_panel, text="Spacing").grid(row=2, column=0, sticky="w")
        for column, (extent, spacing) in enumerate(zip(self.grid_extents, self.grid_spacing), 1):
            ttk.Entry(grid_panel, textvariable=extent, width=9).grid(row=1, column=column, padx=3)
            ttk.Entry(grid_panel, textvariable=spacing, width=9).grid(row=2, column=column, padx=3)
        self.apply_grid_button = ttk.Button(grid_panel, text="Apply Grid", command=self.apply_grid)
        self.apply_grid_button.grid(row=1, column=4, rowspan=2, padx=8)
        ttk.Label(grid_panel, textvariable=self.grid_summary).grid(row=1, column=5, rowspan=2, sticky="w")
        self.update_grid_summary()
        view_controls = ttk.Frame(left)
        view_controls.pack(fill="x")
        ttk.Label(view_controls, text="Drag a block; click circle centre then radius; click to place points.").pack(side="left")
        ttk.Button(view_controls, text="3D View", command=self.open_3d_view).pack(side="right")
        self.plot_detector_button = ttk.Button(view_controls, text="Plot Detector",
                                               command=self.plot_detector, state="disabled")
        self.plot_detector_button.pack(side="right", padx=4)
        ttk.Button(grid_panel, text="GPR Scan", command=self.open_gpr_scan).grid(row=1, column=6, padx=4)
        self.radargram_button = ttk.Button(grid_panel, text="Plot Radargram",
                                           command=self.plot_radargram, state="disabled")
        self.radargram_button.grid(row=2, column=6, padx=4)
        animation_panel = ttk.LabelFrame(left, text="Wave animation (physical coordinates, metres)", padding=5)
        animation_panel.pack(side="bottom", fill="x")
        ttk.Label(animation_panel, text="Field").pack(side="left")
        ttk.Combobox(animation_panel, textvariable=self.animation_field, state="readonly",
                     values=("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), width=4).pack(side="left", padx=3)
        for plane, axis in (("xy", "z"), ("xz", "y"), ("yz", "x")):
            ttk.Checkbutton(animation_panel, text=f"{plane.upper()} {axis}=", variable=self.slice_enabled[plane]).pack(side="left", padx=(6, 0))
            ttk.Entry(animation_panel, textvariable=self.slice_positions[plane], width=6).pack(side="left")
        ttk.Label(animation_panel, text="Every").pack(side="left", padx=(8, 2))
        ttk.Entry(animation_panel, textvariable=self.slice_interval, width=4).pack(side="left")
        ttk.Label(animation_panel, text="samples").pack(side="left")
        self.play_button = ttk.Button(animation_panel, text="Play Last", command=self.play_last, state="disabled")
        self.play_button.pack(side="left", padx=5)
        self.save_slices_button = ttk.Button(animation_panel, text="Save Slices", command=self.save_slices, state="disabled")
        self.save_slices_button.pack(side="left")
        self.display_tabs = ttk.Notebook(left)
        self.display_tabs.pack(fill="both", expand=True)
        scene_tab = ttk.Frame(self.display_tabs)
        self.display_tabs.add(scene_tab, text="Scene")
        self.live_radargram_tab = ttk.Frame(self.display_tabs)
        self.display_tabs.add(self.live_radargram_tab, text="Live Radargram")
        self.canvas = tk.Canvas(scene_tab, background="white", highlightthickness=1,
                                highlightbackground="#999999")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<Motion>", self.circle_preview)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        right = ttk.Frame(body, padding=(12, 0))
        right.pack(side="right", fill="y")
        ttk.Label(right, text="Object properties (metres)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        form = ttk.Frame(right)
        form.pack(fill="x", pady=5)
        labels = [
            ("x0 / x", "x0"), ("y0 / y", "y0"), ("x1", "x1"), ("y1", "y1"),
            ("z0 / z", "z0"), ("z1", "z1"), ("Circle radius", "radius"),
            ("Relative permittivity", "epsilon_r"),
            ("Relative permeability", "mu_r"), ("Conductivity (S/m)", "conductivity"),
            ("Field component", "component"),
        ]
        for row, (label, key) in enumerate(labels):
            ttk.Label(form, text=label).grid(row=row, column=0, sticky="w", pady=2)
            if key == "component":
                widget = ttk.Combobox(form, textvariable=self.values[key], state="readonly",
                                      values=("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), width=12)
            else:
                widget = ttk.Entry(form, textvariable=self.values[key], width=15)
            widget.grid(row=row, column=1, sticky="ew", padx=(8, 0), pady=2)
        material_row = ttk.Frame(right)
        material_row.pack(fill="x", pady=2)
        ttk.Label(material_row, text="Material:").pack(side="left")
        self.material_menu = ttk.Combobox(material_row, textvariable=self.material_choice,
                                          values=(*MATERIAL_PRESETS, "Custom"), state="readonly", width=10)
        self.material_menu.pack(side="left", padx=4)
        self.material_menu.bind("<<ComboboxSelected>>", self.choose_material)
        self.assign_material_button = ttk.Button(material_row, text="Assign Material", command=self.assign_material)
        self.assign_material_button.pack(side="left")
        ttk.Label(right, text="Presets are examples; edit values for your material.\n"
                  "No dispersion; iron uses mu_r=1 as a placeholder.\n"
                  "Metal skin depth may be unresolved on the grid.",
                  justify="left", wraplength=310).pack(anchor="w")
        ttk.Button(right, text="Add using properties", command=self.add_using_form).pack(fill="x", pady=2)
        ttk.Button(right, text="Apply to selected object", command=self.apply_selected).pack(fill="x", pady=2)
        ttk.Button(right, text="Delete selected object", command=self.delete_selected).pack(fill="x", pady=2)
        ttk.Label(right, text="Objects (later blocks override earlier blocks)").pack(anchor="w", pady=(8, 2))
        self.listbox = tk.Listbox(right, height=4, width=38, exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.select_list)
        row = ttk.Frame(right)
        row.pack(fill="x", pady=(8, 0))
        ttk.Label(row, text="Time samples:").pack(side="left")
        ttk.Entry(row, textvariable=self.steps, width=8).pack(side="left", padx=4)
        self.run_button = ttk.Button(row, text="Run", command=self.start)
        self.run_button.pack(side="left", padx=4)
        self.cancel_button = ttk.Button(row, text="Cancel", command=self.cancel.set, state="disabled")
        self.cancel_button.pack(side="left")
        reference_row = ttk.Frame(right)
        reference_row.pack(fill="x")
        self.save_reference_button = ttk.Button(reference_row, text="Save as Reference",
                                                command=self.save_reference, state="disabled")
        self.save_reference_button.pack(side="left")
        ttk.Button(reference_row, text="Open Reference", command=self.open_reference).pack(side="left", padx=4)
        ttk.Checkbutton(right, text="Subtract selected reference", variable=self.use_reference).pack(anchor="w")
        ttk.Label(right, textvariable=self.reference_name, wraplength=310).pack(anchor="w")
        ttk.Label(right, text="Soft Gaussian: 10, center 50, FWHM 50 steps.\n"
                  "Points snap to the containing cell; PML is excluded.\n"
                  "Blocks use cell centres; circles include centres on their boundary.",
                  justify="left", wraplength=310).pack(anchor="w", pady=8)
        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w").pack(fill="x")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def number(self, name: str) -> float:
        try:
            value = float(self.values[name].get())
        except ValueError as exc:
            raise ValueError(f"{name} must be a number.") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite.")
        return value

    def input_grid(self) -> Grid:
        try:
            extents = tuple(float(value.get()) for value in self.grid_extents)
            spacing = tuple(float(value.get()) for value in self.grid_spacing)
        except ValueError as exc:
            raise ValueError("Grid maxima and spacings must be numbers.") from exc
        return grid_from_extents(extents, spacing)

    def update_grid_summary(self) -> None:
        nx, ny, nz = self.grid.shape
        pml = min(self.grid.shape) // 4
        self.grid_summary.set(f"{nx} x {ny} x {nz} cells; {pml} PML cells per side")

    def set_grid(self, grid: Grid) -> None:
        self.grid = grid
        for variable, value in zip(self.grid_extents, grid.size):
            variable.set(str(value))
        for variable, value in zip(self.grid_spacing, grid.spacing):
            variable.set(str(value))
        self.update_grid_summary()

    def apply_grid(self) -> None:
        try:
            grid = self.input_grid()
            validate_mode_grid(self.mode.get(), grid)
            for kind, obj in self.objects:
                try:
                    if isinstance(obj, (MaterialBlock, MaterialCircle)):
                        validate_block(obj, grid)
                    else:
                        validate_point(obj, grid)
                except ValueError as exc:
                    raise ValueError(f"{kind} is invalid on the new grid: {exc}") from exc
        except ValueError as exc:
            messagebox.showerror("Cannot apply grid", str(exc), parent=self.root)
            return
        self.set_grid(grid)
        self.drag_start = None
        self.circle_center = None
        self.draw()
        self.status.set("Grid applied. Check the view z and animation slice positions before running.")

    def require_applied_grid(self) -> None:
        if self.input_grid() != self.grid:
            raise ValueError("Press Apply Grid to use the edited domain settings.")

    def material_edited(self, *_: object) -> None:
        self.material_choice.set("Custom")

    def choose_material(self, _=None) -> None:
        name = self.material_choice.get()
        if name in MATERIAL_PRESETS:
            for key, value in zip(MATERIAL_FIELDS, MATERIAL_PRESETS[name]):
                self.values[key].set(str(value))
            self.material_choice.set(name)

    def assign_material(self) -> None:
        if self.selected is None or not isinstance(self.objects[self.selected][1], (MaterialBlock, MaterialCircle)):
            messagebox.showerror("Assign material", "Select a block first.", parent=self.root)
            return
        kind, block = self.objects[self.selected]
        try:
            er, mur, sigma = (self.number(name) for name in MATERIAL_FIELDS)
            updated = replace(block, epsilon_r=er, mu_r=mur, conductivity=sigma)
            validate_block(updated, self.grid)
        except ValueError as exc:
            messagebox.showerror("Invalid material", str(exc), parent=self.root)
            return
        self.objects[self.selected] = kind, updated
        self.update_list()
        self.draw()
        self.status.set(f"Assigned {self.material_choice.get()} material to selected block.")

    def object_from_form(self, kind: str) -> MaterialBlock | MaterialCircle | Point:
        x, y, z = (self.number(name) for name in ("x0", "y0", "z0"))
        if kind in ("Source", "Detector", "Source & Detector"):
            component = self.values["component"].get()
            point = Point((x, y, z), component)
            validate_point(point, self.grid)
            return point
        er, mur, sigma = (self.number(name) for name in ("epsilon_r", "mu_r", "conductivity"))
        if kind == "Circle":
            block = MaterialCircle((x, y), self.number("radius"), z, self.number("z1"), er, mur, sigma)
        else:
            upper = tuple(self.number(name) for name in ("x1", "y1", "z1"))
            block = MaterialBlock((x, y, z), upper, er, mur, sigma)
        validate_block(block, self.grid)
        return block

    def settings(self) -> SliceSettings:
        planes = tuple(p for p in ("xy", "xz", "yz") if self.slice_enabled[p].get())
        try:
            positions = tuple(float(self.slice_positions[p].get()) for p in planes)
            interval = int(self.slice_interval.get())
        except ValueError as exc:
            raise ValueError("Slice positions must be numbers and interval an integer.") from exc
        settings = SliceSettings(self.animation_field.get(), planes, positions, interval)
        validate_slices(settings, self.grid)
        return settings

    def save_scene(self) -> None:
        try:
            self.require_applied_grid()
            nt = int(self.steps.get())
            view_z = float(self.view_z.get())
            document = scene_data(self.mode.get(), self.objects, nt, view_z, self.settings(), self.grid)
            parse_scene(document)
        except (ValueError, TypeError) as exc:
            messagebox.showerror("Cannot save scene", str(exc), parent=self.root)
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            filetypes=[("Scene JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as output:
                json.dump(document, output, indent=2, allow_nan=False)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot save scene", str(exc), parent=self.root)
        else:
            self.status.set(f"Saved scene: {path}")

    def open_scene(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Scene JSON", "*.json")])
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as source:
                mode, objects, nt, view_z, settings, grid = parse_scene(json.load(source))
            pcb = self.pcb_material
            if mode == "PCB" and pcb is None:
                sim = build_simulation("PCB", (), (), grid)
                pcb = (sim.material[0].copy(), sim.material[2].copy())
        except (OSError, ValueError, MemoryError, FloatingPointError) as exc:
            messagebox.showerror("Cannot open scene", str(exc), parent=self.root)
            return
        self.pcb_material = pcb
        self.set_grid(grid)
        self.mode.set(mode)
        self.objects = objects
        self.selected = None
        self.circle_center = None
        self.drag_start = None
        self.steps.set(str(nt))
        self.view_z.set(str(view_z))
        self.animation_field.set(settings.field)
        self.slice_interval.set(str(settings.interval))
        for plane in ("xy", "xz", "yz"):
            self.slice_enabled[plane].set(plane in settings.planes)
        for plane, position in zip(settings.planes, settings.positions):
            self.slice_positions[plane].set(str(position))
        self.update_list()
        self.draw()
        self.status.set(f"Opened scene: {path}. Play Last refers to the previous run.")

    def play_last(self) -> None:
        if self.slice_data is None:
            messagebox.showerror("No recording", "Run a simulation first.", parent=self.root)
            return
        try:
            show_slice_data(self.slice_data, block=False, autoplay=False)
        except (ValueError, RuntimeError) as exc:
            messagebox.showerror("Cannot play slices", str(exc), parent=self.root)

    def plot_detector(self) -> None:
        if self.last_detector_plot is None:
            messagebox.showerror("No detector data", "Run a simulation first.", parent=self.root)
            return
        times, signals, detectors, difference = self.last_detector_plot
        self.show_results(times, signals, detectors, difference=difference)

    def save_slices(self) -> None:
        if self.slice_data is None:
            messagebox.showerror("No recording", "Run a simulation first.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".npz",
                                            filetypes=[("Slice archive", "*.npz")], confirmoverwrite=False)
        if not path:
            return
        try:
            with Path(path).open("xb") as output:
                np.savez_compressed(output, **self.slice_data)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot save slices", str(exc), parent=self.root)
        else:
            self.status.set(f"Saved last run slices: {path}")

    def save_reference(self) -> None:
        if self.last_reference_data is None:
            messagebox.showerror("No reference", "Run a simulation first.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            filetypes=[("Reference JSON", "*.json")])
        if not path:
            return
        metadata, times, signals = self.last_reference_data
        try:
            with open(path, "w", encoding="utf-8") as file:
                json.dump({"metadata": metadata, "times_s": times.tolist(), "signals": signals.tolist()},
                          file, allow_nan=False)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot save reference", str(exc), parent=self.root)
            return
        self.status.set(f"Saved raw detector signals as reference: {path}")

    def open_reference(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("Reference JSON", "*.json")])
        if not path:
            return
        try:
            reference = load_reference(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot open reference", str(exc), parent=self.root)
            return
        self.reference_data = reference
        self.reference_name.set(f"Reference: {Path(path).name}")
        self.use_reference.set(True)
        self.status.set("Reference selected. Check that it represents the intended background.")

    def set_form(self, obj: MaterialBlock | MaterialCircle | Point) -> None:
        if isinstance(obj, Point):
            for name, value in zip(("x0", "y0", "z0"), obj.position):
                self.values[name].set(f"{value:.6g}")
            self.values["component"].set(obj.component)
        else:
            if isinstance(obj, MaterialCircle):
                for name, value in zip(("x0", "y0", "z0", "z1", "radius"),
                                       (*obj.center, obj.z0, obj.z1, obj.radius)):
                    self.values[name].set(f"{value:.8g}")
            else:
                for name, value in zip(("x0", "y0", "z0"), obj.lower):
                    self.values[name].set(f"{value:.6g}")
                for name, value in zip(("x1", "y1", "z1"), obj.upper):
                    self.values[name].set(f"{value:.6g}")
            for name, value in (("epsilon_r", obj.epsilon_r), ("mu_r", obj.mu_r),
                                ("conductivity", obj.conductivity)):
                self.values[name].set(str(value))
            properties = (obj.epsilon_r, obj.mu_r, obj.conductivity)
            self.material_choice.set(next((name for name, values in MATERIAL_PRESETS.items()
                                           if values == properties), "Custom"))

    def add_using_form(self) -> None:
        kind = self.tool.get()
        if kind == "Select":
            messagebox.showerror("Add object", "Choose a geometry or point tool first.", parent=self.root)
            return
        try:
            obj = self.object_from_form(kind)
        except ValueError as exc:
            messagebox.showerror("Invalid object", str(exc), parent=self.root)
            return
        self.objects.append((kind, obj))
        self.selected = len(self.objects) - 1
        if kind == "Circle":
            self.circle_center = None
            self.canvas.delete("drag_preview")
            self.status.set("Circle added. Click a centre to add another.")
        self.update_list()
        self.draw()

    def apply_selected(self) -> None:
        if self.selected is None:
            messagebox.showerror("Edit object", "Select an object first.", parent=self.root)
            return
        kind = self.objects[self.selected][0]
        try:
            obj = self.object_from_form(kind)
        except ValueError as exc:
            messagebox.showerror("Invalid object", str(exc), parent=self.root)
            return
        self.objects[self.selected] = kind, obj
        self.update_list()
        self.draw()

    def delete_selected(self) -> None:
        if self.selected is not None:
            del self.objects[self.selected]
            self.selected = None
            self.update_list()
            self.draw()

    def update_list(self) -> None:
        self.listbox.delete(0, "end")
        for i, (kind, obj) in enumerate(self.objects):
            if isinstance(obj, Point):
                text = f"{kind} {obj.component} {tuple(round(v, 4) for v in obj.position)}"
            elif isinstance(obj, MaterialCircle):
                text = f"Circle {tuple(round(v, 3) for v in obj.center)} r={obj.radius:.3g}"
            else:
                text = f"Block {tuple(round(v, 3) for v in obj.lower)} - {tuple(round(v, 3) for v in obj.upper)}"
            self.listbox.insert("end", f"{i + 1}. {text}")
        if self.selected is not None:
            self.listbox.selection_set(self.selected)
            self.listbox.see(self.selected)

    def select_list(self, _) -> None:
        selection = self.listbox.curselection()
        self.selected = selection[0] if selection else None
        if self.selected is not None:
            kind, obj = self.objects[self.selected]
            self.tool.set(kind)
            self.set_form(obj)
        self.draw()

    def on_base(self, _) -> None:
        if self.mode.get() == "PCB":
            try:
                validate_mode_grid("PCB", self.grid)
                if self.pcb_material is None:
                    sim = build_simulation("PCB", (), (), self.grid)
                    self.pcb_material = (sim.material[0].copy(), sim.material[2].copy())
            except (OSError, ValueError, MemoryError) as exc:
                self.mode.set("Empty")
                messagebox.showerror("PCB preview", str(exc), parent=self.root)
        self.draw()

    def refresh_view(self, _=None) -> None:
        try:
            z = float(self.view_z.get())
            if not math.isfinite(z) or not 0 <= z < self.grid.size[2]:
                raise ValueError(f"View z must be within 0 <= z < {self.grid.size[2]:g} m.")
        except ValueError as exc:
            messagebox.showerror("Invalid view", str(exc), parent=self.root)
            return
        self.draw()

    def bounds(self) -> tuple[float, float, float, float]:
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        sx, sy, _ = self.grid.size
        scale = max(1e-12, min((width - 70) / sx, (height - 60) / sy))
        return 45.0, 15.0, sx * scale, sy * scale

    def xy_at(self, event) -> tuple[float, float] | None:
        left, top, width, height = self.bounds()
        if not (left <= event.x <= left + width and top <= event.y <= top + height):
            return None
        return ((event.x - left) / width * self.grid.size[0],
                (top + height - event.y) / height * self.grid.size[1])

    def tool_changed(self, *_: object) -> None:
        self.circle_center = None
        self.drag_start = None
        if hasattr(self, "canvas"):
            self.canvas.delete("drag_preview")

    def circle_preview(self, event) -> None:
        if self.tool.get() != "Circle" or self.circle_center is None:
            return
        self.canvas.delete("drag_preview")
        xy = self.xy_at(event)
        if xy is None:
            return
        left, top, width, height = self.bounds()
        cx, cy = self.circle_center
        radius = math.hypot(xy[0] - cx, xy[1] - cy)
        x = left + cx / self.grid.size[0] * width
        y = top + (1 - cy / self.grid.size[1]) * height
        rx, ry = radius * width / self.grid.size[0], radius * height / self.grid.size[1]
        self.canvas.create_oval(x - rx, y - ry, x + rx, y + ry, outline="#111111",
                                dash=(4, 2), tags="drag_preview")

    def press(self, event) -> None:
        self.drag_start = self.xy_at(event)

    def drag(self, event) -> None:
        self.canvas.delete("drag_preview")
        if self.tool.get() != "Block" or self.drag_start is None:
            return
        xy = self.xy_at(event)
        if xy is None:
            return
        left, top, width, height = self.bounds()
        x0 = left + self.drag_start[0] / self.grid.size[0] * width
        y0 = top + (1 - self.drag_start[1] / self.grid.size[1]) * height
        self.canvas.create_rectangle(x0, y0, event.x, event.y, outline="#111111",
                                     dash=(4, 2), tags="drag_preview")

    def release(self, event) -> None:
        self.canvas.delete("drag_preview")
        xy = self.xy_at(event)
        start = self.drag_start
        self.drag_start = None
        if start is None or xy is None:
            return
        kind = self.tool.get()
        if kind == "Select":
            _, _, width, height = self.bounds()
            for i in range(len(self.objects) - 1, -1, -1):
                obj = self.objects[i][1]
                if isinstance(obj, Point):
                    hit = math.hypot((xy[0] - obj.position[0]) * width / self.grid.size[0],
                                     (xy[1] - obj.position[1]) * height / self.grid.size[1]) < 10
                elif isinstance(obj, MaterialCircle):
                    hit = math.hypot(xy[0] - obj.center[0], xy[1] - obj.center[1]) <= obj.radius
                else:
                    hit = obj.lower[0] <= xy[0] <= obj.upper[0] and obj.lower[1] <= xy[1] <= obj.upper[1]
                if hit:
                    self.selected = i
                    self.set_form(obj)
                    self.update_list()
                    self.draw()
                    return
            self.selected = None
            self.update_list()
            self.draw()
            return
        if kind == "Circle":
            if self.circle_center is None:
                self.circle_center = xy
                self.status.set("Circle centre selected; click a point on its radius.")
                return
            center = self.circle_center
            self.circle_center = None
            self.status.set("Click a centre to add a circle.")
            for name, value in zip(("x0", "y0", "radius"),
                                   (*center, math.hypot(xy[0] - center[0], xy[1] - center[1]))):
                self.values[name].set(f"{value:.8g}")
        elif kind == "Block":
            x0, x1 = sorted((start[0], xy[0]))
            y0, y1 = sorted((start[1], xy[1]))
            for name, value in zip(("x0", "y0", "x1", "y1"), (x0, y0, x1, y1)):
                self.values[name].set(f"{value:.8g}")
        else:
            self.values["x0"].set(f"{min(xy[0], self.grid.size[0] - self.grid.spacing[0] / 2):.8g}")
            self.values["y0"].set(f"{min(xy[1], self.grid.size[1] - self.grid.spacing[1] / 2):.8g}")
        self.add_using_form()

    def open_3d_view(self) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        if self.viewer_3d is not None:
            self.viewer_3d[0].lift()
            return
        window = tk.Toplevel(self.root)
        window.title("3D geometry view")
        window.geometry("800x650")
        ttk.Label(window, text="Drag to rotate; use the toolbar or mouse to zoom. Edit geometry in the XY view.").pack()
        notice = ttk.Label(window, wraplength=760, justify="left")
        notice.pack(fill="x", padx=8)
        figure = Figure(figsize=(8, 6))
        axes = figure.add_subplot(111, projection="3d")
        canvas = FigureCanvasTkAgg(figure, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(canvas, window)
        self.viewer_3d = (window, axes, canvas, notice)
        self.viewer_3d_state = None

        def close_viewer() -> None:
            self.viewer_3d = None
            self.viewer_3d_state = None
            window.destroy()

        window.protocol("WM_DELETE_WINDOW", close_viewer)
        self.update_3d_view()

    def update_3d_view(self) -> None:
        if self.viewer_3d is None:
            return
        state = (self.grid, self.mode.get(), tuple(self.objects))
        if state == self.viewer_3d_state:
            return
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        _, axes, canvas, notice = self.viewer_3d
        old_grid = self.viewer_3d_state[0] if self.viewer_3d_state is not None else None
        limits = (axes.get_xlim3d(), axes.get_ylim3d(), axes.get_zlim3d()) if old_grid == self.grid else None
        axes.clear()
        size = self.grid.size
        axes.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
        axes.set_box_aspect(size)
        for i, (kind, obj) in enumerate(self.objects):
            if isinstance(obj, Point):
                color = {"Source": "#df6f00", "Detector": "#008455", "Source & Detector": "#7537a5"}[kind]
                marker = {"Source": "o", "Detector": "^", "Source & Detector": "D"}[kind]
                axes.plot(*([coordinate] for coordinate in obj.position), marker=marker,
                          color=color, linestyle="none", markersize=7)
                label = "SD" if kind == "Source & Detector" else kind[0]
                axes.text(*obj.position, f" {label}{i+1} {obj.component}", color=color)
                continue
            color = "#969fff" if obj.conductivity > 1e4 else "#ffc3c3"
            if obj.epsilon_r == 1 and obj.conductivity == 0:
                color = "#dddddd"
            x0, y0, z0 = obj.lower
            x1, y1, z1 = obj.upper
            if isinstance(obj, MaterialCircle):
                angles = np.linspace(0, 2 * np.pi, 49)[:-1]
                ring = [(obj.center[0] + obj.radius * math.cos(a),
                         obj.center[1] + obj.radius * math.sin(a)) for a in angles]
                bottom = [(x, y, z0) for x, y in ring]
                top = [(x, y, z1) for x, y in ring]
                faces = [bottom, top]
                faces.extend([bottom[j], bottom[(j+1) % len(ring)],
                              top[(j+1) % len(ring)], top[j]] for j in range(len(ring)))
            else:
                bottom = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)]
                top = [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
                faces = [bottom, top]
                faces.extend([bottom[j], bottom[(j+1) % 4], top[(j+1) % 4], top[j]] for j in range(4))
            axes.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors="#777777",
                                                   linewidths=0.3, alpha=0.4))
        if limits is None:
            limits = tuple((0, extent) for extent in size)
        axes.set_xlim3d(*limits[0])
        axes.set_ylim3d(*limits[1])
        axes.set_zlim3d(*limits[2])
        notice.configure(text="Ideal shapes, not grid cells; overlapping materials are not resolved. "
                         "Orange = source, green = detector, purple = source & detector."
                         + (" PCB bitmap geometry is not shown." if self.mode.get() == "PCB" else ""))
        self.viewer_3d_state = state
        canvas.draw_idle()

    def draw(self) -> None:
        self.update_3d_view()
        self.canvas.delete("all")
        left, top, width, height = self.bounds()
        size, shape, spacing = self.grid.size, self.grid.shape, self.grid.spacing
        self.canvas.create_rectangle(left, top, left + width, top + height, fill="#ffffff", outline="black")
        try:
            z = float(self.view_z.get())
        except ValueError:
            return
        if not math.isfinite(z) or not 0 <= z < size[2]:
            return
        if self.mode.get() == "PCB" and self.pcb_material is not None:
            epsilon, sigma = self.pcb_material
            p = (epsilon.shape[0] - shape[0]) // 2
            k = p + cell_index(z, shape[2], spacing[2])
            er = epsilon[p:p+shape[0], p:p+shape[1], k] / EPSILON0
            sig = sigma[p:p+shape[0], p:p+shape[1], k]
            pixels = np.full((*shape[:2], 3), 255, dtype=np.uint8)
            pixels[er > 1.01] = (255, 195, 195)
            pixels[sig > 1e4] = (150, 170, 255)
            image = Image.fromarray(np.flip(pixels.transpose(1, 0, 2), axis=0))
            image = image.resize((max(1, int(width)), max(1, int(height))), Image.Resampling.NEAREST)
            self.preview_image = ImageTk.PhotoImage(image)
            self.canvas.create_image(left, top, image=self.preview_image, anchor="nw")
        for i, (kind, obj) in enumerate(self.objects):
            selected = i == self.selected
            if isinstance(obj, (MaterialBlock, MaterialCircle)):
                # Preview the actual cell-centre inclusion used by the solver.
                k = cell_index(z, shape[2], spacing[2])
                if not obj.lower[2] <= (k + 0.5) * spacing[2] < obj.upper[2]:
                    continue
                x0 = left + obj.lower[0] / size[0] * width
                x1 = left + obj.upper[0] / size[0] * width
                y0 = top + (1 - obj.upper[1] / size[1]) * height
                y1 = top + (1 - obj.lower[1] / size[1]) * height
                color = "#969fff" if obj.conductivity > 1e4 else "#ffc3c3"
                if obj.epsilon_r == 1 and obj.conductivity == 0:
                    color = "#ffffff"
                create_shape = self.canvas.create_oval if isinstance(obj, MaterialCircle) else self.canvas.create_rectangle
                create_shape(x0, y0, x1, y1, fill=color,
                             outline="black" if selected else "#777777", width=3 if selected else 1)
            else:
                x = left + obj.position[0] / size[0] * width
                y = top + (1 - obj.position[1] / size[1]) * height
                color = {"Source": "#df6f00", "Detector": "#008455", "Source & Detector": "#7537a5"}[kind]
                self.canvas.create_oval(x-6, y-6, x+6, y+6, fill=color,
                                        outline="black", width=3 if selected else 1)
                label = "SD" if kind == "Source & Detector" else kind[0]
                self.canvas.create_text(x + 9, y - 10, text=f"{label}{i+1} z={obj.position[2]:.3g}",
                                        anchor="w", fill=color)
        self.canvas.create_text(left + width/2, top + height + 25, text=f"x (m): 0 to {size[0]:g}")
        self.canvas.create_text(15, top + height/2, text=f"y\n(m)\n0 to\n{size[1]:g}")

    def open_gpr_scan(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            messagebox.showerror("GPR scan", "A simulation is already running.", parent=self.root)
            return
        antennas = [obj for kind, obj in self.objects if kind == "Source & Detector" and isinstance(obj, Point)]
        materials = [(kind, obj) for kind, obj in self.objects if isinstance(obj, (MaterialBlock, MaterialCircle))]
        if not antennas or not materials:
            messagebox.showerror("GPR scan", "Add a Source & Detector and at least one target material.",
                                 parent=self.root)
            return
        window = tk.Toplevel(self.root)
        window.title("GPR scan settings")
        window.transient(self.root)
        window.grab_set()
        ttk.Label(window, text="Antenna (other point objects are ignored)").grid(row=0, column=0, sticky="w")
        antenna = ttk.Combobox(window, state="readonly", width=40,
                              values=[f"{i + 1}: {p.component} {p.position}" for i, p in enumerate(antennas)])
        antenna.current(0)
        antenna.grid(row=0, column=1, columnspan=2, sticky="ew")
        ttk.Label(window, text="Scan direction").grid(row=1, column=0, sticky="w")
        axis = ttk.Combobox(window, values=("X", "Y", "Z"), state="readonly", width=8)
        axis.set("X")
        axis.grid(row=1, column=1, sticky="w")
        fields = {}
        for row, (name, value) in enumerate((("Start (m)", antennas[0].position[0]),
                                             ("End (m)", self.grid.size[0] - self.grid.spacing[0] / 2),
                                             ("Resolution (m)", self.grid.spacing[0])), 2):
            ttk.Label(window, text=name).grid(row=row, column=0, sticky="w")
            var = tk.StringVar(value=f"{value:.8g}")
            ttk.Entry(window, textvariable=var, width=15).grid(row=row, column=1, sticky="w")
            fields[name] = var
        ttk.Label(window, text="Select target materials (Ctrl-click for multiple).\n"
                  "All other materials remain in the reference scene.", justify="left").grid(
                      row=5, column=0, columnspan=3, sticky="w", pady=5)
        targets = tk.Listbox(window, selectmode="extended", exportselection=False, height=6, width=58)
        targets.grid(row=6, column=0, columnspan=3, sticky="ew")
        for i, (kind, obj) in enumerate(materials):
            targets.insert("end", f"{i + 1}. {kind} {obj.lower} - {obj.upper}")
        preview = tk.StringVar()
        ttk.Label(window, textvariable=preview, wraplength=500).grid(row=7, column=0, columnspan=3, sticky="w")

        def settings():
            selected = antenna.current()
            if selected < 0:
                raise ValueError("Choose a Source & Detector.")
            points = scan_points(antennas[selected], axis.get(),
                                 float(fields["Start (m)"].get()), float(fields["End (m)"].get()),
                                 float(fields["Resolution (m)"].get()), self.grid.shape, self.grid.spacing)
            return points

        def update_preview(*_):
            try:
                points = settings()
                preview.set(f"{len(points)} positions; {2 * len(points)} simulations. "
                            f"Last position: {points[-1].position}.")
            except ValueError as exc:
                preview.set(str(exc))

        def begin():
            try:
                self.require_applied_grid()
                nt = int(self.steps.get())
                if nt < 3:
                    raise ValueError("Time samples must be at least 3.")
                points = settings()
                selected = tuple(int(i) for i in targets.curselection())
                if not selected:
                    raise ValueError("Select at least one target material.")
                mode, grid = self.mode.get(), self.grid
                validate_mode_grid(mode, grid)
                blocks = tuple(obj for _, obj in materials)
                for block in blocks:
                    validate_block(block, grid)
                for point in points:
                    validate_point(point, grid)
            except ValueError as exc:
                messagebox.showerror("Invalid GPR scan", str(exc), parent=window)
                return
            pml = min(grid.shape) // 4
            estimated = math.prod(n + 2 * pml for n in grid.shape) * 36 * np.dtype(np.float32).itemsize
            if estimated >= 512 * 1024**2 and not messagebox.askyesno(
                    "Large grid", f"Field and material arrays alone require roughly "
                    f"{estimated / 1024**3:.1f} GiB per simulation. Continue?", parent=window):
                return
            self.cancel.clear()
            self.run_button.config(state="disabled")
            self.cancel_button.config(state="normal")
            self.status.set("Initialising GPR scan...")
            scan_axis = axis.get()
            self.initialize_live_radargram(scan_axis, points, grid)

            def worker():
                try:
                    times, traces = run_scan(
                        simulate, mode, blocks, selected, points, nt, self.cancel,
                        lambda i, n, phase, done, total: self.messages.put(
                            ("gpr_progress", i, n, phase, done, total)), grid,
                        lambda i, sample_times, trace: self.messages.put(
                            ("gpr_trace", i, sample_times, trace)))
                    self.messages.put(("gpr_done", scan_axis, points, times, traces, grid))
                except (ValueError, OSError, MemoryError, FloatingPointError, InterruptedError) as exc:
                    self.messages.put(("error", str(exc)))
                except Exception:
                    self.messages.put(("error", traceback.format_exc()))

            self.worker = threading.Thread(target=worker, daemon=True)
            self.worker.start()
            window.destroy()

        for var in fields.values():
            var.trace_add("write", update_preview)
        axis.bind("<<ComboboxSelected>>", update_preview)
        antenna.bind("<<ComboboxSelected>>", update_preview)
        ttk.Button(window, text="Run GPR scan", command=begin).grid(row=8, column=0, pady=8)
        ttk.Button(window, text="Cancel", command=window.destroy).grid(row=8, column=1, pady=8)
        update_preview()

    def plot_radargram(self) -> None:
        if self.last_radargram is None:
            messagebox.showerror("No radargram", "Run a GPR scan first.", parent=self.root)
            return
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        axis, points, times, traces, grid = self.last_radargram
        raw_traces = traces
        coordinates = np.array([p.position["XYZ".index(axis)] for p in points])
        sample_times = times + ((times[1] - times[0]) / 2 if points[0].component.startswith("H") else 0)
        if coordinates[0] > coordinates[-1]:
            coordinates, traces = coordinates[::-1], traces[::-1]
        x_edges = np.r_[coordinates[0] - (coordinates[1] - coordinates[0]) / 2,
                        (coordinates[:-1] + coordinates[1:]) / 2,
                        coordinates[-1] + (coordinates[-1] - coordinates[-2]) / 2]
        t_ns = sample_times * 1e9
        t_edges = np.r_[t_ns[0] - (t_ns[1] - t_ns[0]) / 2,
                        (t_ns[:-1] + t_ns[1:]) / 2,
                        t_ns[-1] + (t_ns[-1] - t_ns[-2]) / 2]
        window = tk.Toplevel(self.root)
        window.title("GPR radargram - target minus reference")
        def save_radargram():
            path = filedialog.asksaveasfilename(parent=window, defaultextension=".npz",
                                                 filetypes=[("Radargram NPZ", "*.npz")],
                                                 confirmoverwrite=False)
            if not path:
                return
            try:
                with Path(path).open("xb") as output:
                    np.savez_compressed(output, axis=axis, positions_m=[p.position for p in points],
                                        component=points[0].component, times_s=times, traces=raw_traces,
                                        grid_shape=grid.shape, spacing_m=grid.spacing)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Cannot save radargram", str(exc), parent=window)

        ttk.Button(window, text="Save radargram data", command=save_radargram).pack()
        fig = Figure(figsize=(8, 6))
        ax = fig.subplots()
        limit = float(np.max(np.abs(traces)))
        if limit == 0:
            limit = 1.0
        image = ax.pcolormesh(x_edges, t_edges, traces.T, cmap="seismic",
                              vmin=-limit, vmax=limit, shading="flat")
        ax.invert_yaxis()
        ax.set_xlabel(f"{axis} position (m)")
        ax.set_ylabel("Time (ns; MATLAB time index convention)")
        fig.colorbar(image, ax=ax, label=f"{points[0].component} difference")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(canvas, window)
        canvas.draw()

    def initialize_live_radargram(self, axis: str, points: tuple[Point, ...], grid: Grid) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.figure import Figure

        for child in self.live_radargram_tab.winfo_children():
            child.destroy()
        figure = Figure(figsize=(8, 5))
        axes = figure.subplots()
        axes.set_title("Waiting for the first completed scan position")
        axes.set_xlabel(f"{axis} position (m)")
        axes.set_ylabel("Time (ns; MATLAB time index convention)")
        axes.invert_yaxis()
        controls = ttk.Frame(self.live_radargram_tab)
        controls.pack(fill="x", padx=5, pady=4)
        ttk.Label(controls, text="Display style:").pack(side="left")
        self.live_radargram_style_control = ttk.Combobox(
            controls, textvariable=self.live_radargram_style, state="readonly",
            values=("Seismic", "Grayscale"), width=12)
        self.live_radargram_style_control.pack(side="left", padx=5)
        self.live_radargram_style_control.bind(
            "<<ComboboxSelected>>", self.set_live_radargram_style)
        canvas = FigureCanvasTkAgg(figure, master=self.live_radargram_tab)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.live_radargram = {
            "axis": axis,
            "points": points,
            "grid": grid,
            "times": None,
            "traces": [],
            "axes": axes,
            "canvas": canvas,
        }
        self.live_radargram_image = None
        self.live_radargram_colorbar = None
        canvas.draw()
        self.display_tabs.select(self.live_radargram_tab)

    def set_live_radargram_style(self, _event=None) -> None:
        image = self.live_radargram_image
        state = self.live_radargram
        if image is None or state is None:
            return
        image.set_cmap("seismic" if self.live_radargram_style.get() == "Seismic" else "gray_r")
        self.live_radargram_colorbar.update_normal(image)
        state["canvas"].draw_idle()

    def update_live_radargram(self, index: int, times: np.ndarray, trace: np.ndarray) -> None:
        from matplotlib.colors import Normalize

        state = self.live_radargram
        if state is None:
            return
        if state["times"] is None:
            state["times"] = times
        state["traces"].append(trace)
        traces = np.stack(state["traces"])
        points = state["points"][:len(traces)]
        axis = state["axis"]
        axis_index = "XYZ".index(axis)
        coordinates = np.array([point.position[axis_index] for point in points])
        if coordinates[0] > coordinates[-1]:
            coordinates = coordinates[::-1]
            traces = traces[::-1]
        if len(coordinates) > 1:
            half_step = abs(coordinates[1] - coordinates[0]) / 2
        else:
            half_step = state["grid"].spacing[axis_index] / 2
        x_edges = (coordinates[0] - half_step, coordinates[-1] + half_step)
        sample_times = state["times"]
        if points[0].component.startswith("H"):
            sample_times = sample_times + (sample_times[1] - sample_times[0]) / 2
        t_ns = sample_times * 1e9
        half_time_step = (t_ns[1] - t_ns[0]) / 2
        extent = (x_edges[0], x_edges[1], t_ns[-1] + half_time_step, t_ns[0] - half_time_step)
        limit = float(np.max(np.abs(traces)))
        if limit == 0:
            limit = 1.0
        if self.live_radargram_image is None:
            self.live_radargram_image = state["axes"].imshow(
                traces.T,
                cmap="seismic" if self.live_radargram_style.get() == "Seismic" else "gray_r",
                vmin=-limit, vmax=limit,
                aspect="auto", interpolation="nearest", origin="upper", extent=extent)
            self.live_radargram_colorbar = state["canvas"].figure.colorbar(
                self.live_radargram_image, ax=state["axes"],
                label=f"{points[0].component} difference")
        else:
            self.live_radargram_image.set_data(traces.T)
            self.live_radargram_image.set_extent(extent)
            self.live_radargram_image.set_norm(Normalize(vmin=-limit, vmax=limit))
            self.live_radargram_colorbar.update_normal(self.live_radargram_image)
        state["axes"].set_title(f"Live radargram - position {index}/{len(state['points'])}")
        state["axes"].set_xlim(x_edges)
        state["canvas"].draw_idle()

    def start(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            self.require_applied_grid()
            nt = int(self.steps.get())
            if nt < 3:
                raise ValueError("Time samples must be at least 3.")
            blocks = tuple(obj for kind, obj in self.objects if kind in ("Block", "Circle")
                           and isinstance(obj, (MaterialBlock, MaterialCircle)))
            sources = tuple(obj for kind, obj in self.objects if kind in ("Source", "Source & Detector")
                            and isinstance(obj, Point))
            detectors = tuple(obj for kind, obj in self.objects if kind in ("Detector", "Source & Detector")
                              and isinstance(obj, Point))
            if not sources or not detectors:
                raise ValueError("Place at least one source and one detector.")
            mode = self.mode.get()
            validate_mode_grid(mode, self.grid)
            slices = self.settings()
            grid = self.grid
            metadata = reference_metadata(mode, grid, sources, detectors, nt)
            reference = self.reference_data if self.use_reference.get() else None
            if self.use_reference.get() and reference is None:
                raise ValueError("Select a reference or uncheck reference subtraction.")
            if reference is not None and reference[0] != metadata:
                raise ValueError("Reference does not match the grid, sources, detectors, time samples, "
                                 "base geometry or solver settings. Select a compatible reference.")
        except (ValueError, OSError) as exc:
            messagebox.showerror("Cannot run", str(exc), parent=self.root)
            return
        pml = min(grid.shape) // 4
        padded_cells = math.prod(n + 2 * pml for n in grid.shape)
        estimated_bytes = padded_cells * 36 * np.dtype(np.float32).itemsize
        if estimated_bytes >= 512 * 1024**2:
            if not messagebox.askyesno(
                "Large grid",
                f"The padded grid has {padded_cells:,} cells. Field and material arrays alone "
                f"are roughly {estimated_bytes / 1024**3:.1f} GiB; temporary arrays and slice "
                "recordings need additional memory. Continue?",
                parent=self.root,
            ):
                return
        self.cancel.clear()
        self.run_button.config(state="disabled")
        self.cancel_button.config(state="normal")
        self.status.set("Initialising simulation...")

        def worker() -> None:
            try:
                times, signals, recording = simulate(mode, blocks, sources, detectors, nt, self.cancel,
                                                      lambda done, total: self.messages.put(("progress", done, total)),
                                                      slices, grid)
                if reference is not None:
                    ref_times, ref_signals = reference[1], reference[2]
                    if not np.allclose(times, ref_times, rtol=1e-12, atol=0):
                        raise ValueError("Reference sample times do not match this simulation.")
                    with np.errstate(over="raise", invalid="raise"):
                        plotted = signals.astype(np.float64) - ref_signals
                else:
                    plotted = signals
                self.messages.put(("done", times, signals, detectors, recording, metadata, plotted,
                                   reference is not None))
            except (ValueError, OSError, MemoryError, FloatingPointError, InterruptedError) as exc:
                self.messages.put(("error", str(exc)))
            except Exception:
                self.messages.put(("error", traceback.format_exc()))

        self.worker = threading.Thread(target=worker, daemon=True)
        self.worker.start()

    def poll(self) -> None:
        try:
            while True:
                message = self.messages.get_nowait()
                if message[0] == "progress":
                    self.status.set(f"Simulation: {message[1]} / {message[2]} steps")
                elif message[0] == "gpr_progress":
                    self.status.set(f"GPR {message[3]}: position {message[1]}/{message[2]}, "
                                    f"step {message[4]}/{message[5]}")
                elif message[0] == "gpr_trace":
                    self.update_live_radargram(message[1], message[2], message[3])
                elif message[0] == "gpr_done":
                    self.run_button.config(state="normal")
                    self.cancel_button.config(state="disabled")
                    self.status.set("GPR scan complete.")
                    self.last_radargram = (message[1], message[2], message[3], message[4], message[5])
                    self.radargram_button.config(state="normal")
                elif message[0] == "error":
                    self.run_button.config(state="normal")
                    self.cancel_button.config(state="disabled")
                    self.status.set(message[1])
                    messagebox.showerror("Simulation stopped", message[1], parent=self.root)
                else:
                    self.run_button.config(state="normal")
                    self.cancel_button.config(state="disabled")
                    self.status.set("Simulation complete.")
                    self.last_reference_data = (message[5], message[1], message[2])
                    self.save_reference_button.config(state="normal")
                    self.last_detector_plot = (message[1], message[6], message[3], message[7])
                    self.plot_detector_button.config(state="normal")
                    self.plot_detector()
                    self.slice_data = message[4]
                    if self.slice_data is not None:
                        self.play_button.config(state="normal")
                        self.save_slices_button.config(state="normal")
                        self.play_last()
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def show_results(self, times: np.ndarray, signals: np.ndarray, detectors: tuple[Point, ...],
                     *, difference: bool = False) -> None:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure

        window = tk.Toplevel(self.root)
        window.title("Scattered-field estimate (signal - reference)" if difference else "Detector signals")
        controls = ttk.Frame(window)
        controls.pack(fill="x", padx=5, pady=5)
        ttk.Label(controls, text="Gain start (ns)").pack(side="left")
        start_entry = ttk.Entry(controls, width=9)
        start_entry.insert(0, "0")
        start_entry.pack(side="left", padx=5)
        ttk.Label(controls, text="Gain rate (dB/ns)").pack(side="left")
        rate_entry = ttk.Entry(controls, width=9)
        rate_entry.insert(0, "0")
        rate_entry.pack(side="left", padx=5)
        fig = Figure(figsize=(8, 5))
        components = {point.component.lower()[0] for point in detectors}
        if len(components) == 2:
            axes = dict(zip(("e", "h"), np.atleast_1d(fig.subplots(2, 1, sharex=True))))
        else:
            axes = {next(iter(components)): fig.subplots()}
        traces = []
        for i, (point, signal) in enumerate(zip(detectors, signals)):
            ax = axes[point.component.lower()[0]]
            sample_times = times if point.component.lower().startswith("e") else times + (times[1] - times[0]) / 2
            sample_times_ns = sample_times * 1e9
            line, = ax.plot(sample_times_ns, signal, label=f"D{i+1} {point.component} {point.position} m")
            traces.append((line, sample_times_ns, signal))
        for component, ax in axes.items():
            ax.set_ylabel("E (V/m)" if component == "e" else "H (A/m)")
            ax.legend()
            ax.grid(True)
        list(axes.values())[-1].set_xlabel("Time (ns; MATLAB time index convention)")
        fig.tight_layout()
        canvas = FigureCanvasTkAgg(fig, master=window)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        NavigationToolbar2Tk(canvas, window)

        def apply_gain() -> None:
            try:
                start = float(start_entry.get())
                rate = float(rate_entry.get())
                if not math.isfinite(start) or not math.isfinite(rate) or start < 0 or rate < 0:
                    raise ValueError("Gain start and rate must be finite, non-negative numbers.")
                with np.errstate(over="raise", invalid="raise"):
                    adjusted = [
                        signal.astype(np.float64) * np.exp(
                            (math.log(10) / 20) * rate * np.maximum(sample_times_ns - start, 0)
                        )
                        for _, sample_times_ns, signal in traces
                    ]
            except ValueError as exc:
                messagebox.showerror("Invalid time gain", str(exc), parent=window)
                return
            except FloatingPointError:
                messagebox.showerror("Invalid time gain", "Gain is too large to display.", parent=window)
                return
            for (line, _, _), signal in zip(traces, adjusted):
                line.set_ydata(signal)
            for ax in axes.values():
                ax.relim()
                ax.autoscale(enable=True, axis="y")
            canvas.draw_idle()

        ttk.Button(controls, text="Apply gain", command=apply_gain).pack(side="left", padx=5)

    def close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno("Simulation running", "Cancel the simulation and close?", parent=self.root):
                return
            self.cancel.set()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    Editor(root)
    root.mainloop()


if __name__ == "__main__":
    main()
