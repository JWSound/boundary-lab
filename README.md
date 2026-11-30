# Boundary Lab

<img src="assets/mainwindow.png" alt="Boundary Lab main window" width="700">

Boundary Lab is a GUI-based multiphysics acoustic simulation tool for loudspeaker design. It generates or imports loudspeaker meshes, infers exterior BEM, interior FEM, or coupled FEM-BEM-LEM solving from a configured physical system, and presents acoustic and electroacoustic results in a desktop application. Ath is bundled with permission from Marcel Batik.

### [Follow the official development thread on DIYAudio](https://www.diyaudio.com/community/threads/boundary-lab.440847/)

## Features

- 3D mesh viewport for generated geometry and imported `.msh` files
- Design generation through [Ath4](https://at-horns.eu/) (separate Ath/Wine setup on macOS)
- Physical-system editor for exterior BEM, interior FEM, and coupled FEM-BEM-LEM models
- Prescribed-velocity and linear electrodynamic transducer components
- Channel controls for level, polarity, delay, and HPF/LPF crossover shaping
- Horizontal/vertical directivity, on-axis response, spinorama, excursion, maximum-SPL, and impedance plots
- Data exporting into .txt files and images for external analysis
- 3D balloon directivity viewer
- Project save/load with readable, backward-compatible `.blab.json` files

If modeling in Autodesk Fusion, the [Fusion2Msh](https://github.com/JWSound/fusiontomsh) add-in is strongly recommended for quick imports of mesh files into Boundary Lab.

## Windows quick start

1. Download a stable source archive from [Releases](https://github.com/JWSound/boundary-lab/releases/latest), extract it, and double-click `01_install_update_boundary-lab.bat`.
   For an older Git installation, first replace the updater with the `.bat` asset from the latest release; older copies still pull `main`.
2. Follow the guided prompts. The installer creates the Python environment and
   installs the BEAT Engine solver and can optionally prepare its Julia
   CPU, NVIDIA CUDA, and AMD ROCm environments.
3. If the installer adds Git, Python, or Julia, close it and run it again when
   instructed so Windows can refresh the available commands.
4. Double-click `02_start_boundary_lab.bat` to launch Boundary Lab.


## Solver Requirements

Boundary Lab uses BEAT Engine for numerical solving of exterior, interior, or coupled systems. BEAT Engine is an open-source acoustic solver platform written in Julia that is downloaded automatically as a pinned package as part of Boundary Lab. See [BEAT dependency setup](docs/advanced/BEAT%20Local%20Dependency.md) for updates and contributor overrides.

### BEAT Engine CUDA GPU Solver Requirements

* NVIDIA Maxwell-generation or newer GPU
* Latest NVIDIA Studio/Game Ready driver recommended
* [Julia](https://julialang.org/downloads/manual-downloads/) installed and available on `PATH`

To prepare the Julia environment, from the repository root run:

```bash
python -m beat_engine instantiate --backend cuda
```

### BEAT Engine ROCm GPU Solver Requirements

* AMD GPU supported by the installed ROCm/HIP SDK and operating system; check AMD's [Windows support matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/shared/hipsdk/reference/system-requirements.html) or [Linux compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
* Compatible AMD GPU driver and ROCm installation (HIP SDK on Windows), including rocBLAS and rocSOLVER
* [Julia](https://julialang.org/downloads/manual-downloads/) installed and available on `PATH`

To prepare the Julia environment, from the repository root with Boundary Lab's Python environment activated, run:

```bash
python -m beat_engine instantiate --backend rocm
```

The Windows installer can detect an existing AMD SDK and prepare the ROCm environment. See [BEAT Engine AMD ROCm setup](docs/advanced/beat-engine-rocm.md) for SDK configuration and runtime verification.

### BEAT Engine CPU Solver Requirements

* Intel, AMD, or ARM CPU
* [Julia](https://julialang.org/downloads/manual-downloads/) installed and available on `PATH`

To prepare the Julia environment, from the repository root run:

```bash
python -m beat_engine instantiate --backend cpu
```

##

GPU solving VRAM requirements scale quadratically with mesh element count for exterior BEM solving. Below are estimated VRAM requirements for various element counts:

| Total BEM Elements | Estimated VRAM |
|---:|---:|
| 1,000 | ~2 MB |
| 2,000 | ~8 MB |
| 3,000 | ~18 MB |
| 5,000 | ~50 MB |
| 7,000 | ~98 MB |
| 10,000 | ~200 MB |
| 15,000 | ~450 MB |
| 20,000 | ~800 MB |


## Application Installation

From the repository root run:

```bash
python -m pip install -e ".[gui]"
```

## Run The GUI

```bash
blab gui
```

## Boundary Lab Deploy

[Boundary Lab Deploy](https://github.com/JWSound/boundary_lab_deploy) is a
standalone array prediction tool built on BEAT Engine. Boundary Lab exports
`.blabsp` speaker packages. Level 1 provides continuous radiated pressure for
pattern superposition. Level 3 provides a continuous interior model for coupled
array prediction. Both use the project's frequency limits. See
[Exporting speaker packages](docs/Inputs%20and%20Outputs.md#exporting-speaker-packages)
for the data available at each level and the corresponding reader capabilities.

## Development

Create scoped branches and pull requests targeting `main`. Stable users should
install a [published release](https://github.com/JWSound/boundary-lab/releases/latest).
See [development and releases](docs/development.md) for setup, engine upgrades and
release qualification.

## Documentation

- [Installation and Setup](docs/Installation%20and%20Setup.md)
- [BEAT dependency setup](docs/advanced/BEAT%20Local%20Dependency.md)
- [User Guide](docs/User%20Guide.md)
- [Boundary Lab Server setup](docs/Boundary%20Lab%20Server.md)
- [Physical System Model](docs/Physical%20System%20Model.md)
- [Interior FEM Solver](docs/advanced/Interior%20FEM%20Solver.md)
- [Coupled Solver](docs/Coupled%20Solver.md)
- [Model Assumptions](docs/Model%20Assumptions.md)
- [Inputs and Outputs](docs/Inputs%20and%20Outputs.md)
- [Advanced CLI workflow](docs/advanced/cli-workflow.md)
- [Local MCP integration](docs/advanced/mcp.md)
- [Generator Plugin API](docs/advanced/geometry-provider-api.md)
- [Server developer reference](docs/advanced/boundary-lab-server_advanced.md)
- [BEAT Engine Core](docs/advanced/beat-engine-core.md)
- [BEAT Engine CPU](docs/advanced/beat-engine-CPU.md)
- [BEAT Engine AMD ROCm](docs/advanced/beat-engine-rocm.md)
- [BEAT Engine CUDA](docs/advanced/beat-engine-CUDA.md)
- [Forward Beam Shape plot](docs/advanced/forward-beam-shape.md)
