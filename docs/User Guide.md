# Main Window

The main window is a dockable workspace containing:

- the Generator dock;
- the 3D mesh preview;
- horizontal and vertical isobars, acoustic impedance, on-axis response, and
  spinorama plots;
- the command strip and status readout.

<img src="../assets/mainwindow.png" alt="Boundary Lab main window" width="700">

Panels can be resized, rearranged, floated, or closed. Reopen a closed panel
from the **View** menu.

## Generator

The **Generator** dock contains the editor supplied by each design's Generator
Plugin. Reopen it with **View > Generator**. The bundled Ath plugin edits Ath
`.cfg` text. Use **File > Import Ath Design...** and **Export Ath Design...** to
exchange Ath designs with other tools. Importing while a different plugin's
design is selected creates a separate Ath design; export is available for Ath
designs only.

Click **+** in the Generator pane to add a design. Choose a generator by name
from the menu. When Ath is the only available generator, **+** adds an Ath
design immediately. New projects start with an Ath design.

Open **Edit > Generator Plugins...** to manage plugins. Ath is built in and
always enabled. Use **Open install folder**, copy a plugin folder there, then
**Rescan** and enable it. Only enable plugins you trust because they execute
Python inside Boundary Lab. Click **OK** to save or **Cancel** to discard
selection changes. Existing designs retain their plugin and saved source.

Plugin management is unavailable during preparation, generation, or solving.
Changes to loaded plugin code require a restart, shown in the plugin's status.
Missing or disabled plugins preserve design source and generated results; enable
or repair the plugin to edit and generate again.

<img src="../assets/scripteditor.png" alt="Ath waveguide design editor" width="300">

Ath scripts can be added, removed, and renamed using the tab controls at the top of the editor pane. To rename a script, double click its tab. Multi-script workflows can be useful for complex multiway designs (see /examples/MultiAth+Mesh_3WayIntegrated), or workflows where you might be comparing outputs on the same script with different values by copy/pasting it into multiple script tabs and enabling/disabling them in the `Mesh Config` window.

## 3D Mesh Preview

The preview displays every enabled generated and imported mesh. Rigid surfaces
are gray, moving surfaces are blue, and FEM-BEM interface surfaces are green.
Mirrored images are shaded darker when X or XY symmetry is active. Hover over a
surface to see its mesh name, physical-group name and tag, and element count.
The viewport footer shows model dimensions. The right side of the main status bar
shows BEM and FEM pressure unknowns per frequency for active meshes assigned to
physical-system regions. BEM counts exterior pressure nodes after mesh preparation.
FEM counts nodes in the selected volumes before condensation. A zero means there
are no active unknowns of that type. A dash means the count is unavailable.

<img src="../assets/3dviewport.png" alt="3D mesh preview" width="500">

The red, blue, and yellow axes represent X, Y, and Z. The acoustic reference
axis is +Z, and observation points are positioned relative to the global
origin. Use **Meshes** to change a mesh's scale or XYZ translation.

For a coupled system, the two buttons in the preview title bar can isolate the
bounded interior or unbounded exterior region. They are disabled when the
project does not contain the corresponding region type.

## Plot Views

Plots are enabled from the **View** menu and update as frequencies complete
when live plot streaming is enabled. Use the save button in a plot's title bar
to export that plot as a PNG. Horizontal and vertical isobars also provide
buttons to capture and clear contour overlays.

Each isobar's **Traces** menu selects the channels contributing to that plot.
All channels are selected initially. Select one channel to isolate its directivity,
or several to view their combined response, including phase interference and
the configured channel gain, delay, polarity, and crossover. The selected response
is normalized at that plane's configured reference angle. Horizontal and vertical
selections are independent and do not change other plots or the channel settings.
Clearing every channel leaves an empty plot; select a channel to restore it.

Plot image and plot data exports follow that plot's selection. The **File > Export
Polar Data** command continues to export the full system. Previous-solve comparisons
use the current selection with the previous solve's channel data; captured contours
remain frozen for comparison. Results without retained complex channel data show
the combined response with **Traces** disabled. Selection is kept during the session
and live updates, but is not saved in the project.

<img src="../assets/plotviewer.png" alt="Boundary Lab plot panel" width="400">

All plot types share the same mouse interactions:

- Press and drag the left mouse button to position a crosshair. The crosshair
  remains after release; double-click the plot to remove it.
- Hold the right mouse button to show the previous completed solve. Releasing
  the button or moving the pointer outside the plot restores the current solve.

The comparison gesture becomes available after a new solve has replaced a
previous completed result. Multi-curve plots report the raw cursor coordinates
rather than snapping to one curve.

## Menu Bar

### File Menu

<img src="../assets/filemenu.png" alt="File menu" width="250">

- **New Project** clears the current design, mesh, physical-system, channel,
  and solved-result state after prompting for unsaved changes.
- **Save Project** writes to the current project using its existing format.
- **Save Project As** creates a compressed `.blab` package. Select **Include solved results** to reopen plots and adjust channel settings after loading. Ordinary saves remember this choice.
- **Open Project** loads packaged `.blab` projects and legacy `.blab.json` projects.
- **Open Recent** lists recently opened projects and can clear that history.
- **Import/Export Ath Design** reads or writes the active Ath design's
  editable design source.
- **Export Polar Data** writes horizontal and vertical response text files.
- **Export On-Axis Data** writes SPL and phase for each solved channel.

The **On-Axis Frequency Response** dock provides a **Traces** menu for showing
or hiding the summed response and individual channels. The phi icon button adds
matching dotted phase traces, wrapped between -180 and 180 degrees, on a right
axis with a fixed -180 to 600 degree display range. Magnitude traces remain solid,
and the summed response is always black. Phase is available when the solve retains
complex channel-basis pressure. On-axis phase removes the propagation time from
the acoustic origin to the configured polar observation distance. On-axis text
exports use the same reference, including any channel delay changes made after
the solve. Solver quantities, channel delay and crossover processing, and
displayed/exported phase all use the standard audio `exp(+i omega t)` convention.
Legacy negative-time packages are converted when loaded.

The **Group Delay** dock derives source-referenced delay in milliseconds from
the complex on-axis response. It provides **Sum** and per-channel traces with a
**Traces** menu, removes propagation time to the observation point, and responds
to channel delay, trim, polarity, crossover, and correction changes made after
the solve. Values more than 40 dB below each trace's peak are hidden because
group delay is not meaningful near response nulls. The derivative uses the
solved frequency samples directly, so denser frequency spacing produces a more
detailed curve.

The **Transducer Excursion** dock is available for systems containing
electrodynamic transducers. It plots synthesized excursion magnitude in
millimetres for each transducer, with a **Traces** menu for hiding individual
components. Excursion uses the same channel gain, polarity, delay, crossover,
and normalized channel correction as the acoustic response.

The **Maximum SPL** dock is initially empty. Press **M** to configure the
one-way peak Xmax in millimetres and rated Pmax in watts per physical driver
for each voltage-only electrodynamic channel. Set both values to zero to
disable a channel. Boundary Lab saves the ratings in the project, immediately
refreshes an existing compatible solve, and automatically calculates the
configured curves after subsequent completed exterior or coupled solves. The
calculation applies the same voltage to parallel components and uses the most
restrictive component. Mixed prescribed-velocity/electrodynamic channels are
omitted.

Maximum SPL is a physical capacity projection from the raw equal-voltage solve
basis. Channel Voltage, Trim, crossover, polarity, delay, and channel
normalization do not alter it. Pmax is converted to an RMS voltage limit
using each component's Re (or Re' when semi-inductance is enabled), while Xmax
is treated as peak and compared with the peak displacement derived from the
RMS solve basis. The linear model does not include thermal compression,
amplifier voltage/current limits, or excursion-dependent motor parameters.

New **Prescribed Velocity** components in exterior BEM and coupled FEM-BEM projects default to
a shared motion axis with **Automatic from surface normals** selected. Choose
**Manual** to enter an X/Y/Z direction, and use **Flip** to reverse it. The direction is normalized;
its length does not change the source speed. Automatic inference reports its
confidence and requires a manual direction when the selected surfaces do not
identify a clear axis. One axis applies to all surfaces selected for the component.

Saved surface-normal sources retain their existing behavior: each face receives the same
normal velocity, multiplied by its boundary's relative velocity weight. With a
single direction, that velocity is additionally multiplied by the signed dot
product of the face normal and the unit axis. Existing projects keep their
surface-normal motion until explicitly changed. Use the component editor's
**Surface-normal velocity / Axial velocity** selector to switch modes. For a
coupled source, the same axis drives every assigned FEM and BEM surface; FEM
normals point out of the acoustic volume, independently of input triangle winding.
Opposing sides therefore receive the appropriate opposite normal components.
Interior-only FEM projects still support only surface-normal prescribed sources.
Under X or XY symmetry, a prescribed axis must lie in all active symmetry planes.

Coupled axial sources assigned to FEM surfaces require an engine worker advertising
`coupled_source_profiles: ["uniform_normal", "rigid_translation"]`. Older workers
reject the request and require an engine update and restart; they do not silently
substitute normal motion.

Use **View > Show Motion Directions** to inspect saved axial assignments in the
Mesh Preview. One yellow arrow per component shows its positive mechanical
direction before channel polarity or phase. For saved surface-normal sources,
the arrow shows the local normal at a representative face. Legacy driven
surfaces without a physical-component model are included. Arrow lengths are
illustrative, not velocity magnitudes. The arrow follows a visible assigned
surface, including symmetry images, and is offset toward the camera so reversed
mesh winding cannot bury it. Other geometry still occludes it; hide enclosure
surfaces to inspect an enclosed driver. Surface hover text identifies the motion
assignment. The toggle
starts off and remains selected across preview rebuilds during the application
session. No solve is required.

The **Acoustic Impedance** dock reports dimensionless normalized acoustic load
impedance, `Z / (rho*c*Sd)`. For exterior-only prescribed-velocity sources,
`Sd` is the symmetry-completed physical surface area weighted by each boundary's
motion coefficient. For single-direction prescribed sources, it is the sum of
absolute projected face areas with the same weights and physical symmetry
copies. Tangential motion with zero projected area can still be solved, but
normalized impedance is unavailable. For electrodynamic transducers, it is the average projected
area of the two diaphragm sides; Boundary Lab warns before solving if those
areas differ by more than 10%. Coupled FEM-BEM solves report each transducer's
net acoustic self load, including its interior and exterior loading; the other
transducer velocities are mathematically held at zero when each self trace is
recovered. Real and imaginary traces can be hidden together per component with
the **Traces** menu. Frequencies at which the coupled velocity basis is too
small or ill-conditioned are left as gaps. Interior-FEM-only solves do not
currently populate this plot. Saved canonical solve quantities retain the raw
generalized impedance in N*s/m for reproducibility.

The **Electrical Impedance** dock reports the driving-point load of each
voltage-driven channel in ohms. Electrodynamic transducers assigned to the same
channel are treated as electrically paralleled, including the full driver count
represented by symmetry. The **Traces** menu controls individual channels and
the phi icon adds matching dotted phase traces. Phase wraps between -180 and
180 degrees while the right axis retains the fixed -180 to 600 degree display
range used by the on-axis plot. Prescribed-velocity and mixed-source channels
are omitted. Electrical impedance is a property of the linear load, so changing
Voltage, Trim, polarity, delay, crossover, or normalized response correction
after the solve does not change the impedance curve. Interior-FEM-only solves
do not currently populate this plot.

All application file and directory pickers share one last-used directory. It
is remembered between application sessions, falls back to an existing folder
if the saved location disappears, and changes only after a selection is
accepted.

Project files do not contain solved results or solver-backend choices. They do
contain reproducibility-related observation and visualization preferences; on
open, Boundary Lab asks before applying values that differ from the current
application settings.

### View Menu

<img src="../assets/viewmenu.png" alt="View menu" width="260">

The View menu shows or hides the design editor, mesh preview, and eight plot
panels. **Balloon Plot** opens its own window and is enabled only when the
current solve contains spherical samples.

### Edit and About Menus

**Edit > Project Configuration…** opens settings saved with the current project.
**Edit > Preferences…** opens settings for this installation. **About** contains
diagnostics, donation information, and the bundled help guide.

## Project Configuration

### Observation Sampling

**Observation distance** sets the radius from the origin. **Polar angle step**
sets horizontal and vertical sample spacing. Spinorama processing requires
10-degree spacing or finer. Enable **Include 3D balloon samples** to sample the
full sphere during a solve. **Balloon angular spacing** controls how densely
the sphere is sampled. At 2.5 degrees, the solve requests about 6,600 points.

Changes to sampling can require a new solve. Boundary Lab asks before clearing
existing results. Frequency limits and count are in the command strip beside
**Solve**.

### Plot Presentation

<img src="../assets/project-configuration.png" alt="Plot Presentation tab with horizontal and vertical reference angles" width="550">

- **Directivity normalization** sets the horizontal and vertical reference angles.
  The horizontal angle also supplies the reference for **Impose Channel Normalization**.
- **Spinorama reference** sets the reference axes for the on-axis and listening-window curves.
- **Fractional-octave smoothing** starts off. Enabling it smooths directivity, Spinorama, and balloon plots.
- **Display range minimum** and **maximum** set the displayed and exported directivity range in dB.
- **Isobar contour interval** sets the color steps. Choose 0 dB for smoothly interpolated colors.

Presentation changes refresh existing results. Project files restore their saved
settings automatically. To use the current configuration for future projects,
select **Use as defaults for new projects** and click **OK**. This includes the
frequency sweep, channel normalization, and stitch tolerance. Older projects
use those defaults for any missing settings.

With balloon samples available, the globe button in the **Spinorama** dock
enables full-sphere Sound Power, PIR, and Spherical DI. Listening Window,
Early Reflections, and ERDI then use every native horizontal and vertical
sample inside their standard angular sectors. Turning it off restores the
CEA-2034-style 10-degree horizontal and vertical calculation.

## Preferences

<img src="../assets/preferences.png" alt="Application preferences" width="550">

- **Compute and connections** selects the solver backend. Remote solves show
  the server connection settings. Local CUDA solves offer **Reuse CUDA Worker
  Memory** for faster consecutive solves. [CUDA memory reuse](advanced/beat-engine-CUDA.md#reusing-cuda-worker-memory-between-solves)
- **Interactive performance** controls the field cache, field updates while moving
  observation planes, and the streaming and interpolation quality of live plots.
  Completed solves use final plot quality.
- **Appearance** defaults to Light. System and Dark are also available.

## Command Strip

The command strip contains geometry generation and solve controls, entry points
for project configuration, logarithmic frequency-range controls, and the
current status message.

<img src="../assets/commandstrip.png" alt="Command strip" width="800">

### Generate

**Generate (F7)** runs the active design through its Generator Plugin. With
Ath, Boundary Lab stages the design script, captures Gmsh geometry from Ath's
blab mode, meshes and cleans it in a cancellable worker, and loads the final
surface mesh into the project and preview. **Stop (Shift+F5)** terminates either
the active Ath process or a Gmsh meshing operation that cannot complete.
Managed generated artifacts are stored below `runs/generated_geometry`.

### Solve and Stop

**Solve (F5)** infers the numerical path from **System > Regions**:

- one unbounded exterior and no bounded regions uses exterior BEM;
- one or more bounded FEM regions and no unbounded region uses interior FEM;
- one or more bounded FEM regions plus one unbounded exterior uses the coupled
  FEM-BEM path.

**Stop (Shift+F5)** requests cooperative cancellation. A backend may finish
the in-flight frequency before stopping; completed frequencies remain
available for plotting and export. BEAT Engine CPU and CUDA keep a persistent
Julia worker between solves, including after ordinary cancellation, so later
solves can reuse the initialized process.

## Meshes

The **Meshes** window lists generated geometry and imported `.msh` files.

<img src="../assets/mesheswindow.png" alt="Meshes window" width="700">

Generated rows are locked to their design documents. Imported rows can be
enabled, disabled, renamed, removed, scaled, translated, or replaced. **Replace
.msh** is available for one selected imported row and preserves that row's
identity so region, boundary, interface, and component references continue to
work when the replacement retains the same physical-group names. `.msh` files
may also be dragged into the table.

Choose **Off**, **X**, or **XY** symmetry here. Reduced meshes must lie in the
positive-X, or positive-X/positive-Y, fundamental domain. Symmetry is available
for local BEAT Engine CPU/CUDA and for servers that advertise support.

When the application regains focus, it checks enabled imported source files
for external changes. Changed BEM and FEM meshes are reloaded automatically.
If a configured interface depends on a changed mesh, Boundary Lab verifies the
pair and rebuilds the derived conforming BEM interface mesh when necessary.

## Channels

Channels apply post-solve synthesis to independently solved component bases.
They are useful for multiway interference and crossover studies.

<img src="../assets/channelconfig.png" alt="Channels window" width="600">

- **Name** identifies the channel used by components.
- **Voltage** sets the nominal voltage shared by electrodynamic transducers on
  the channel. It is unavailable when the channel contains a
  prescribed-velocity source.
- **Impose Channel Normalization** starts off. Enabling it flattens each channel's magnitude at the horizontal
  reference angle before gain, delay, and filtering. Click **Apply** to update the
  response using the existing channel basis.
- **Trim dB**, **Polarity**, and **Delay ms** apply complex channel weights.
- **HPF/LPF Type** and **Frequency** define idealized analog crossover transfer
  functions.
- **PEQ** opens the channel's parametric equalizer. The number on the button
  counts enabled bands. Each column is an analog peaking filter. Enable a band
  and set its center frequency (1–100,000 Hz), Q (0.05–100), and gain (±30 dB).
  Higher Q narrows the affected frequency range.

Drag an enabled band's dot horizontally for frequency and vertically for gain.
Scroll up over a dot to increase Q or down to decrease it. Hold **Shift** for
finer adjustments. Hover to highlight the band column. Click repeatedly to cycle
through overlapping dots. The dashed curve shows the selected band alone.
Each dot marks its own band settings, so it can sit away from the solid combined
response. Click empty plot space to clear the selection.

The preview shows the combined gain of enabled bands only. It updates as you
edit, independently of the simulation frequency grid. The actual channel drive
includes both PEQ magnitude and phase after normalization. Use **Add Band** to
expand the bank up to 32 columns, **Remove Last** to drop the final column, or
**Reset** to disable and reset all bands. **Cancel** discards the current edit.
Choose **OK** to keep the bank in the channel row, then **Apply** in the
channel window to update results.

Applying channel changes resynthesizes existing basis results without running
the acoustic solver again. The ordinary plots refresh immediately; balloon
data is resynthesized only while its window is open.

## System

The **System** window is the physical-model editor for exterior BEM, interior
FEM, and coupled FEM-BEM projects. Every active surface defaults to **Rigid**.
The UI has no unassigned or unused surface state.

### Regions

<img src="../assets/regionswindow.png" alt="System Regions tab" width="700">

For exterior or coupled work, create exactly one **Unbounded Exterior** region
and assign its BEM surface mesh or meshes. Add a **Bounded Interior** for each
FEM chamber, choose its tetrahedral mesh and physical volume group, and set its
**Material**. A project containing bounded regions but no unbounded region is a
valid interior-only FEM project.
New projects enable **Stitch exterior region meshes** for adjoining parts of one
continuous surface. The adjacent **Stitch tolerance** sets the maximum joining
distance in millimeters. Turn stitching off for disconnected closed bodies.

An exterior-only system supports prescribed-velocity components. Interior and
coupled systems also support linear electrodynamic components. The Interfaces
tab is enabled only when both bounded and unbounded regions exist.

The **Material** cell of a bounded region is a button that shows the current
material and opens the material dialog:

- `Air` is lossless air.
- `Air – loss 0.02` is air with a homogeneous FEM bulk loss factor.
- `JCA – Melamine foam` or `JCAL – Custom` is a porous fill and the preset its
  values came from, or `Custom`.

The exterior region is always air, so its button is disabled. To damp only part
of an enclosure, mesh the damping material as its own physical volume group and
add a second bounded region on the same mesh with that group. Then choose a
porous material for it. Leave the faces between the two volume groups out of
every physical surface group so that they become a region seam and sound passes
through. A tagged surface there defaults to Rigid in both regions and becomes a
thin rigid partition. See [Physical System Model](Physical%20System%20Model.md#region-seams)
for the seam rules and `examples/porous_layer_tube` for an example.

#### Material dialog

**Model** selects **Air**, **JCA** (Johnson–Champoux–Allard), or **JCAL** (JCA
with Lafarge's static thermal permeability). Air shows only the **FEM bulk loss
factor η**. A lossless air region opens as JCA with the first preset, ready to
become a damping fill. A region with a bulk loss factor opens as Air. Cancel
leaves the region unchanged.

For JCA and JCAL, **Preset** fills the parameters from one of nine materials in
J.-F. Allard and N. Atalla, *Propagation of Sound in Porous Media*, 2nd ed.,
Wiley 2009. The line below it names the source table:

| Preset | φ | σ [Pa·s/m²] | α∞ | Λ / Λ′ [µm] | ρ₁ [kg/m³] | Source |
|---|---|---|---|---|---|---|
| Soft foam | 0.99 | 10 900 | 1.02 | 100 / 130 | 8.8 | Table 11.5 (Foam (3)), p. 271 |
| Open-cell foam | 0.98 | 6 600 | 1.03 | 200 / 380 | 11.2 | Table 11.9 (Foam), p. 276 |
| Melamine foam | 0.99 | 12 569 | 1.02 | 78 / 192 | 8.85 | Table 13.1, p. 328 |
| Soft fibrous | 0.98 | 25 000 | 1.02 | 90 / 180 | 30 | Table 11.2, p. 254 |
| Felt | 0.99 | 23 000 | 1.4 | 64 / 131 | 66 | Table 11.5 (Felt (1)), p. 271 |
| Blanket | 0.98 | 34 000 | 1.18 | 60 / 86 | 41 | Table 11.4 (Blanket (1)), p. 270 |
| Mineral wool | 0.95 | 34 000 | 1.0 | 40 / 80 | 90 | Table 12.2, p. 293 |
| Glass wool | 0.94 | 40 000 | 1.06 | 56 / 110 | 130 | Table 11.8, p. 275 |
| Rock wool | 0.94 | 135 000 | 2.1 | 49 / 166 | 130 | Table 13.2, p. 337 |

No preset includes a measured static thermal permeability. The book has no data
for typical loudspeaker waddings such as polyester, BAF, or Sonofil. For those,
enter manufacturer or measured values as **Custom**.

The fields are **Porosity φ**, **Flow resistivity σ** [Pa·s/m²], **Tortuosity
α∞**, **Viscous length Λ** [µm], and **Thermal length Λ′** [µm]. JCAL adds
**Static thermal permeability k₀′** [m²]. When you switch to JCAL, the dialog
prefills k₀′ = φΛ′²/8, the value at which JCAL equals JCA. Replace it with a
measured value if you have one. Editing any field switches **Preset** to
**Custom**. Choosing a preset again overwrites the fields. The project stores
all values in SI units with the preset name, or `custom`.

**Frame** selects **Rigid** or **Limp**. Limp adds **Frame density ρ₁**
[kg/m³] and shows the decoupling frequency F_d = σφ²/(2πρ₁). Below F_d the
light frame moves with the air, and well above it the frame acts as rigid. Use
Limp for light, loose wadding and Rigid for stiff, heavy, or bonded materials.
[Model Assumptions](Model%20Assumptions.md#porous-region-materials) explains
when each model and frame applies and what they do not represent.

Invalid or missing values are listed in red below the fields and disable
**OK**. A thermal length shorter than the viscous length is shown as a
warning and can be accepted.

A porous region may have rigid and moving boundaries, interfaces to the
exterior, and region seams. Wall Impedance, thermoviscous wall losses, and
plane-wave terminations on its boundaries stop the solve with a message naming
the boundary, because the material already carries the losses. Coupled porous
projects solve with BEAT Engine CPU or CUDA; ROCm and Metal reject them, and
also reject a coupled region seam between Air regions with different bulk loss
factors.

A porous region needs a finer mesh than air: at least 11 first-order or 3
second-order elements per porous wavelength at the highest solve frequency.
`blab project validate <project.blab.json> --json` reports a coarser region
under `warnings` as `porous_mesh_too_coarse`, with the needed edge length.
**Solve** shows the same findings (and a thermal length shorter than the viscous
length) in a **Validation warnings** message before it starts; the solve still
runs. Remesh that volume with a smaller element size and import it again.

Velocity-derived displays (Particle Velocity Magnitude and Acoustic Flow Arrows)
use the air density inside porous regions and are not accurate there. Pressure
displays and all other results are. See
[Model Assumptions](Model%20Assumptions.md#porous-region-limitations).

### Boundaries

<img src="../assets/boundarieswindow.png" alt="System Boundaries tab" width="700">

Select a boundary row to outline its surface in light green in the visible 3D viewport.

Classify each region surface as **Rigid**, **Moving**, or—where applicable—
**Interface** or **Plane-wave tube termination**. A bounded rigid surface may
additionally use a rigid-backed porous lining via **Wall Impedance**. The Miki
model accepts lining thickness and airflow resistivity; disabling it restores
the hard-wall condition. Miki models a thin lining as a wall property of an
air region. To resolve a thick fill as a volume, use a porous region Material
instead. Porous regions do not accept Wall Impedance. A plane-wave termination is a bounded-only anechoic
Robin boundary intended for a locally one-dimensional tube mode.

Moving boundaries must be owned by exactly one component. An FEM and BEM port
mouth uses two interface boundary assignments, one in each acoustic region.

### Interfaces

<img src="../assets/interfaceswindow.png" alt="System Interfaces tab" width="700">

**Build/Identify Interfaces** pairs configured bounded and unbounded interface
surfaces, makes the BEM side conform to the authoritative FEM boundary facets
when needed, and validates node, face, and normal-orientation mappings. The
original imported files are not overwritten. Multiple tagged openings may
share the same surrounding BEM surface. This tab is enabled only when both
bounded FEM and unbounded BEM regions exist.

### Components

<img src="../assets/componentswindow.png" alt="System Components tab" width="700">

Components own one or more moving boundaries and route their solved reference
response to an application channel. The editor supports **Prescribed Velocity**
and **Electrodynamic Transducer** components.

<img src="../assets/componenteditorwindow.png" alt="Component editor" width="500">

Each selected surface has a **Relative Velocity** in dB, allowing a dome and
surround to share a component while using different motion amplitudes.
Ath-generated driver groups are initially seeded as prescribed-velocity
components.

Electrodynamic components use direct Re, Le, Bl, Mmd, Cms, and Rms parameters.
Use **Import Driver…** and **Export Driver…** in the component editor to reuse
these parameters as manufacturer-independent `.txt` files. Keep one file per
driver in a folder of your choice. Import fills the editor; the component's
existing name, surfaces, channel, motion direction, and rear chamber are
preserved. Confirm the editor to keep the changes, or cancel to discard them.
The project stores the imported values and does not depend on the source file.

The first nonblank line is the driver name, followed by `parameter=value`
lines. Use decimal points and optionally scientific notation. The required
parameters are `Bl` (N/A), `Cms` (m/N), `Rms` (N·s/m), `Mmd` (g),
`Le` (mH), and `Re` (Ω). `Mmd` is dry moving mass; `Mms` is not interchangeable.
Optional `Sd` (cm²) is retained as reference information, not used to override
the geometry-derived diaphragm area. `Pmax` and `Xmax` are ignored on import
and omitted on export; configure those limits per channel in Maximum SPL.

An optional semi-inductance section begins with `Re'`, followed by `Leb`,
`Le`, `Ke`, and `Rss`, and requires `SemiInductance=0` or `1`.
The second `Le` belongs to this section, not the ordinary voice-coil inductance.
Re′ and Rss use Ω, Leb and Le use mH, and Ke uses sH.
Disabled zero placeholders do not replace ordinary driver values. The second
`Rms` and `Ams` entries are inactive damping data; enabled `Damping` or `LossyLe`
models are rejected. Export writes supported parameters and disabled model
placeholders, without preserving unsupported data.

The **Semi-Inductance** button beside Le optionally opens the advanced Re′,
Leb, Le, Ke, and Rss voice-coil impedance model.
The solver retains a 2.83 V reference basis, while the channel Voltage control
scales that basis after the solve. Their rigid-translation motion axis can be
inferred from the selected surface normals or entered manually. In a symmetry
model, Boundary Lab also infers whether moving surfaces are cut by the active
planes and reports how many distinct components exist in the fully mirrored
system. The same readout includes the completed projected diaphragm area in
cm². When explicit front and rear faces differ in projected area by more than
10%, a highlighted warning identifies both values.

Enable **Lumped sealed rear chamber** and enter its net air volume in litres to
represent a small sealed chamber that is not included as a FEM acoustic
region. The volume field is locked while the option is disabled. This adds an
ideal linear air-spring load using the automatically calculated projected
area; do not enable it when the rear chamber is already meshed, because that
would model the same compliance twice. There is no manual component-symmetry
multiplier.

See [Physical System Model](Physical%20System%20Model.md) for the object model
and [Coupled Solver](Coupled%20Solver.md) for numerical requirements and
limitations.

## Observation Planes

Observation-plane properties control the plane geometry, sampling resolution,
result response, frequency, and viewport display metric. Real, imaginary, and
animated instantaneous pressure use a diverging color map centered on zero.

The properties dialog shows only controls relevant to the selected display.
SPL supports automatic scaling or manual minimum/maximum values; Normalized SPL
lets you set the displayed range below 0 dB. **Animate Cycle** is available for
Pressure, Particle Velocity Magnitude, and Flow Arrows.
SPL, Normalized SPL, and Phase can sweep frequency but do not animate a cycle.

**Pressure** uses a **Real | Imaginary** component toggle in place of separate
dropdown entries. The same toggle appears for static **Acoustic Flow Arrows**:
Real shows active intensity and Imaginary shows reactive intensity, with the
legend and intensity-scale label identifying the selected quantity. Reactive
intensity describes the quadrature component of complex intensity, not net
time-averaged energy transport. **Animate Cycle** hides the toggle and shows
physical instantaneous pressure or particle velocity; stopping animation restores
the chosen component. Existing saved Real/Imaginary Pressure selections are preserved.

Interior, Exterior, and Combined planes can display **Particle Velocity Magnitude**
and **Acoustic Flow Arrows** with BEAT CPU or CUDA. Combined planes automatically
use FEM fields inside bounded acoustic regions and BEM fields in exterior air.
Boundary Lab derives complex particle velocity from the pressure gradient and
the region density, then colors the magnitude display in
metres per second with an automatic color maximum or a user-specified limit.
**Animate Cycle** shows physical instantaneous particle speed from the retained
RMS phasors, using a color range that stays fixed throughout the cycle.
Flow arrows show active or reactive intensity while static and in-plane particle
velocity while animated. Solid interiors and exterior samples too close to the
BEM boundary are omitted. The existing density and scale controls apply across
both acoustic regions; changing the display does not require another solve when
the boundary traces were retained.

For Interior planes, selecting **Element Field** with **Acoustic Flow Arrows**
shows full 3D vectors throughout the visible, clipped FEM volume, with translucent
tetrahedra as context. Static arrows show 3D active or reactive intensity; **Animate Cycle**
shows instantaneous 3D particle velocity. **Arrow density** controls equal spacing
throughout the volume, with an internal sample limit for responsiveness. The
existing scale controls apply, and **Invert clip side** selects the visible side.
**Smooth Field** retains the planar arrows.

The **Pressure color range** is automatic by default and uses a symmetric range
based on the current pressure field. To keep the scale fixed while changing or
sweeping frequency, clear **Automatic** and enter the positive limit in Pa. The
viewport then uses `-limit` to `+limit`; values outside that interval saturate
at the end colors. Reducing the limit makes low-amplitude spatial variation
more visible when a localized pressure peak would otherwise dominate the
automatic scale. The selected manual limit is stored with the observation
plane in the project file.

With a plane selected in the viewport, use **W** for Move, **E** for Rotate,
and **R** for Scale. Drag the axis arrows to translate the plane or the square
corner grips to resize it. Controls keep a consistent screen size when zooming.

In Rotate mode, each colored spoke ends in a two-arrow knob. Hover over the
red, green, or blue knob to see the dial for the plane's local X, Y, or Z axis.
Drag the knob or either arrow to rotate. The spoke's starting direction marks
0° for that drag. The knob follows the applied angle around the ring.
The inner band has 45° ticks with heavier marks at each quarter-turn.
The middle and outer bands have 10° and 5° ticks. Drag near a tick to snap
to its angle, or between the bands for continuous rotation.
Nearly edge-on axes use a face-on radar to keep the ticks accessible.
Release to finish a change, or press **Escape** during a drag to restore the
plane's starting geometry.

The manual pressure color limit accepts whole pascal values and starts at 10 Pa.

## Frequency Controls

Drag the two **Frequency range** handles or type an exact frequency in either box.
The left box sets the minimum and the right box sets the maximum. Each endpoint
stops 1 Hz from the other. **Frequencies** sets the number of logarithmically
spaced samples in the sweep.

## Balloon Plot

After a solve with spherical sampling enabled, choose **View > Balloon Plot**.

<img src="../assets/balloon.png" alt="3D directivity balloon" width="500">

The viewer includes:

- a rotatable and zoomable 3D directivity balloon whose vertices are the
  original Fibonacci-sphere solve samples;
- a frequency slider, SPL color scale, and 6 dB surface contours that update
  while the slider is dragged;
- horizontal, vertical, and on-axis guides;
- a rotatable polar protractor with 30-degree spokes and 6 dB rings;
- radar and isobar slice plots for the current frequency and slice angle;
- the Forward Beam Shape diagnostic plot.

The viewer includes every frequency completed before the solve ended. Use its
**File > Export Balloon Data** action to write `metadata.json`, `topology.npz`,
`spl_db.npy`, and `radius_norm.npy`. The schema preserves the original sample
directions, shared triangle topology, frequency axis, normalized SPL, and
normalized radius values; XYZ surface positions can be reconstructed from the
documented direction and radius mapping. Guide geometry, contours, and slice
plots are not included.

<img src="../assets/forwardbeamshape.png" alt="Forward Beam Shape plot" width="500">

See [Forward Beam Shape Plot](advanced/forward-beam-shape.md) for the meaning
and limitations of that diagnostic.
