# FDTD UI

This project simulates electromagnetic fields using a three-dimensional FDTD
solver and provides a desktop editor for materials, sources, detectors, and
field animations.

## Requirements and installation

- Python 3.13 is recommended. Python 3.13.17 was used to verify dependency
  imports and a small simulation. Other versions have not been verified; the
  project does not currently declare a supported version range.
- Tkinter and a graphical desktop are needed for the UI and plots. Tkinter is
  normally included in the Windows Python installer.
- NumPy, Pillow, and Matplotlib are listed in `requirements.txt`.

In PowerShell, from the project directory:

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check that Tkinter is available with:

```powershell
.\.venv\Scripts\python.exe -m tkinter
```

This should open a small Tk window. If it does not, install or repair the
Tcl/Tk component of your Python installation.

## Start the editor

```powershell
.\.venv\Scripts\python.exe fdtd_ui.py
```

1. Select **Empty** for an empty domain or **PCB** for the supplied bitmap
   geometry. PCB mode uses the files in `waveguide_PCB`.
2. Set the physical domain maximum and grid spacing in metres, then select
   **Apply Grid**. The default grid is 100 x 100 x 50 cells at 0.01 m
   spacing. PCB mode requires this default grid.
3. Select **Block** and drag on the XY view to add a rectangular block, or
   select **Circle** and click its centre followed by a point on its radius.
   The circle is extruded between its z bounds to form a cylinder. Set the
   z bounds and material properties in the property panel. Circle centre
   coordinates use x0 and y0; its radius can also be edited in the panel. Select a material
   preset and **Assign Material**, or enter custom values. Use **Apply to
   selected object** to apply property edits.
   Select **Splash** and click the XY view to create a randomized set of
   material cells at the current view z. Set the splash diameter in grid cells
   and fill percentage beside the canvas instructions; 100% fills the circle,
   while lower percentages select unique cells at random. A 0% fill creates no
   object. Select a splash and use the same material controls to assign or edit
   its material. Each splash occupies one grid cell in z.
   Right-click an object on the canvas or in the object list to select it.
   The properties panel shows only fields that apply to the selected object
   type; use **Apply to selected object** to save edits.
   Select **3D View** to open a rotatable, zoomable view of the domain, blocks,
   cylinders, sources and detectors. It updates as you edit; creation and editing
   remain in the XY view. Orange markers indicate sources and green markers
   indicate detectors.
4. Select **Source** and click in the XY view; set its z position and field
   component. Repeat with **Detector**. Place at least one of each and use
   **Apply to selected object** after editing its properties. Alternatively,
   select **Source & Detector** to excite and record the same component at
   the same location.
5. Set **Time samples** and **Max solver workers**, then select **Run**. Detector signals open in a plot.
   The gain controls change the display only; use a gain rate of zero to see
   the original signal. **Plot Detector** reopens the last completed run's
   plot, even after scene edits. Reopened plots start with zero gain; the
   data stays in memory until the application closes or another run completes.
6. To animate fields, choose a field component, select one or more XY/XZ/YZ
   planes and their physical coordinates, and run the simulation. The animation
   opens paused. Use **Play Last** to replay it or **Save Slices** to save an
   NPZ archive.

To estimate scattering, first run a scene containing the intended background,
without the object of interest. Select **Save as Reference** to save the last
run's raw detector traces. Then add or change the object, select **Open
Reference**, and run with **Subtract selected reference** checked. The detector
plot shows the new trace minus the reference; the animation still shows the
new run's total field. Uncheck subtraction to plot the total detector signal.
Saving a reference always saves the last run's raw signal, even if its plot
showed a difference.

The grid, base mode, PCB bitmaps, sources, detectors, time samples and solver
source model must match the reference. Material objects can differ deliberately;
make sure unchanged objects and the rest of the background are appropriate.
The reference is the scene you ran, not an automatically generated air scene.
The difference is a scattered-field estimate, not calibrated S11.

### GPR line scan

1. Add the background material (for example concrete) first, then add the
   target blocks, circles, or splashes afterward. Later objects override earlier ones.
2. Place a **Source & Detector**. Its component and the two coordinates
   perpendicular to the scan remain fixed.
3. Select **GPR Scan**, choose the antenna and X, Y or Z direction, then
   enter start, end and positive resolution in metres. The displayed count
   and last position update as you edit; the endpoint is included only when
   reached by the resolution. Reverse scans are supported.
4. Select one or more material objects as targets (Ctrl-click for multiple).
   All unselected objects and the base remain in the reference scene.
5. Optionally select **Run reference and target in parallel**. It is off by
   default; when enabled, the two simulations for each position run together.
   Each can use up to **Max solver workers** threads, so CPU and memory use
   increase and a speedup is not guaranteed. Run the scan; **Cancel** stops
   both simulations between solver steps.

Each position uses two independent simulations: reference without the
selected targets, then the full scene. Other sources and detectors and the
single-run reference setting are ignored. The **Live Radargram** tab updates
after each position's reference and target simulations complete. Use **Display
style** to switch live between Seismic (red/blue) and Grayscale; this changes
the colors only and does not normalize traces. The plot shows only target
minus reference, with position horizontally and time increasing downward.
**Plot Radargram** reopens the completed scan.
Points map to containing cells; requested positions must map to distinct
cells. **Save radargram data** writes the completed difference traces, times,
positions, component and grid to an NPZ file. Failed or cancelled scans leave
the previous completed result intact.

This is an illustrative point-source field difference, not a physical antenna
model or calibrated S11. It includes all changes caused by adding the targets,
including multiple scattering. The vertical axis is time, not depth, and the
source pulse delay must be considered when interpreting reflections. Existing
circles are vertical cylinders, not horizontal pipes. Large scans can take a
long time: N positions require 2N full 3D runs.

Use **Save Scene** and **Open Scene** to save and restore geometry and run
settings as JSON. PCB scenes reference the bitmap files rather than embedding
them. A saved slice archive can be replayed without running a simulation:

```powershell
.\.venv\Scripts\python.exe fdtd.py --play fdtd_slices.npz
```

Coordinates refer to the unpadded physical domain; PML absorbing layers are
added outside it. Points map to the containing grid cell. Circles include XY
cell centres on or inside their radius and z cell centres in their half-open
z bounds; the entire circle must fit within the XY domain. Later material blocks
override earlier blocks, including circles. Sources add the step-to-step change
of a Gaussian (amplitude 10, centre 50 and FWHM 50 time steps) to the chosen
field component and its split fields. This is an uncalibrated soft source,
not a prescribed field waveform or calibrated current; the measured waveform
depends on the scene. A colocated detector records the total field, including
excitation and returning waves. References saved with the previous source model
cannot be reused; run and save the reference again.

**Max solver workers** limits the threads used for field updates, for both
single runs and GPR scans. Choose from 1 to the logical CPU count reported by
Python; the default is 3 or the available count if smaller. This is not an OS
CPU-affinity limit and does not limit other threads in Python or its libraries.
For parallel GPR, the limit applies separately to each of the two simulations.
Small padded grids (under 300,000 cells) still run sequentially to avoid thread
overhead. This machine-specific setting is not stored in scene files.

More workers are not necessarily faster: the solver performs many NumPy array
operations and can be limited by memory traffic and thread overhead. Compare
run times for your grid, and consider lower settings if extra workers do not
help. Parallel updates may use additional temporary memory. No extra packages
or CUDA are required.

## Limitations

- Detector plots are field traces, not calibrated S11 or S21 measurements.
- Material presets are illustrative and nondispersive; resolve the geometry
  and relevant wavelengths with a sufficiently fine grid.
- The 3D view shows ideal object shapes, not grid cells or the final material
  after overlaps. PCB bitmap geometry is not shown in the 3D view.
- Simulations and animations can require substantial memory, especially on
  fine 3D grids.
- The standalone `fdtd.py` simulation command currently fails because its
  default grid does not match the supplied PCB bitmaps. Use the editor to run
  simulations; the `--play` command above is unaffected.
