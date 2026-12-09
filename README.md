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
4. Select **Source** and click in the XY view; set its z position and field
   component. Repeat with **Detector**. Place at least one of each and use
   **Apply to selected object** after editing its properties.
5. Set **Time samples** and select **Run**. Detector signals open in a plot.
   The gain controls change the display only; use a gain rate of zero to see
   the original signal.
6. To animate fields, choose a field component, select one or more XY/XZ/YZ
   planes and their physical coordinates, and run the simulation. The animation
   opens paused. Use **Play Last** to replay it or **Save Slices** to save an
   NPZ archive.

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
override earlier blocks, including circles. Sources impose a hard Gaussian pulse on the chosen
field component, so a detector at the same cell and component records the
imposed source rather than an independent reflected field.

## Limitations

- Detector plots are field traces, not calibrated S11 or S21 measurements.
- Material presets are illustrative and nondispersive; resolve the geometry
  and relevant wavelengths with a sufficiently fine grid.
- Simulations and animations can require substantial memory, especially on
  fine 3D grids.
- The standalone `fdtd.py` simulation command currently fails because its
  default grid does not match the supplied PCB bitmaps. Use the editor to run
  simulations; the `--play` command above is unaffected.
