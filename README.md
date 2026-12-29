<h1 align="center">KineticWorld</h1>

<p align="center">
  <strong>4D spatiotemporal scene reconstruction and interactive world visualization.</strong>
</p>

<p align="center">
  <a href="#architecture"><img src="https://img.shields.io/badge/Scene-4D%20Gaussian%20Splatting-2B5B84?style=flat-square&amp;labelColor=18181B" alt="4D Gaussian Splatting"></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Rasterizer-Custom%20CUDA%2012.8-4D7C0F?style=flat-square&amp;labelColor=18181B&amp;logo=nvidia&amp;logoColor=white" alt="Custom CUDA 12.8 Rasterizer"></a>
  <a href="#architecture"><img src="https://img.shields.io/badge/Refiner-Difix3D%2B%20%C2%B7%20DA--V2-0F766E?style=flat-square&amp;labelColor=18181B" alt="Difix3D+ and Depth Anything V2"></a>
  <a href="#output"><img src="https://img.shields.io/badge/World%20Store-Chunked%20LOD%20%C2%B7%204K%20PLY-5B4B8A?style=flat-square&amp;labelColor=18181B" alt="Chunked LOD World Store and 4K PLY Export"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Sensors-AV2%20%C2%B7%20PandaSet%20%C2%B7%20HW4-3F3F46?style=flat-square&amp;labelColor=18181B" alt="Argoverse 2, PandaSet, and Tesla HW4"></a>
</p>

KineticWorld reconstructs persistent 3D environments from calibrated driving sequences. It fuses multi-camera imagery, depth, ego poses, and tracked object geometry to separate static surroundings from dynamic traffic in a unified world frame.

One run produces the original capture video, a persistent chunked world archive, four visual exports, and a local interactive viewer. Once built, the archived world can be re-rendered, inspected, or exported to PLY without running reconstruction again.

## Showcase

### Drive

**Urban Corridor**

Multi-camera reconstruction along a commercial corridor lined with storefronts and dense roadside traffic, fusing 7.37M static and 0.34M dynamic splats.

https://github.com/user-attachments/assets/a6a24e07-fcc6-4fd2-a0e5-96411148c118

**Downtown Intersection**

Downtown crosswalk and intersection traversal with surrounding vehicles, pedestrians, and storefront facades reconstructed across 5.87M static and 0.36M dynamic splats.

https://github.com/user-attachments/assets/207f54c0-dd32-4153-a6e7-39e899e09184

**Boulevard Turn**

Wide urban avenue approach with turning traffic, tree-lined medians, and open-sky depth completion built from 7.95M static and 0.23M dynamic splats.

https://github.com/user-attachments/assets/f78084f6-bfc0-4745-9357-2056b6bea1e4

### Dynamics

**Urban Corridor — Dynamic Layers**

Same commercial corridor as Urban Corridor, isolating the accumulated static environment in grayscale while highlighting tracked vehicles and ego motion in amber.

https://github.com/user-attachments/assets/c6e952a3-5483-4c04-9741-12f605f04265

<sub>Source data: Argoverse 2 Sensor Dataset, © 2021 Argo AI, LLC. Adapted visualizations under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</sub>

### Result Views

Each capture exports four complementary views of the same drive.

| View | Description |
| --- | --- |
| **Drive** | Original reconstructed driving sequence with a synchronized multi-camera composite. |
| **Atlas** | Height-colored final spatial map with a full-map overview and a guided regional tour. |
| **Dynamics** | Static surroundings and moving traffic rendered as distinct visual layers. |
| **Evolution** | Chronological playback from historical checkpoints and recorded movers, ending with a tour of the final scene. |

The gallery plays all four exported videos directly. Click **Explore** on any card to inspect the archived geometry with orbit, pan, zoom, and timeline controls. **Atlas** displays the static final map, while the other modes scrub through recorded history. Interactive views render straight from the archived splats for fast inspection, so they skip some of the heavier photometric passes applied to the offline videos.

## Architecture

```mermaid
flowchart TB
    A(["Calibrated Sensor Sequence<br/>AV2 · PandaSet · HW4"]) --> B["Frame Sync & SE(3) Ego Poses"]
    B --> C["Multi-Modal Depth Fusion<br/>LiDAR · Depth Anything V2"]

    C --> D["Static Spatial Mapping<br/>Streaming 3D Gaussians"]
    C --> E["Dynamic Scene & OBB Carving<br/>Custom CUDA Carving"]

    D --> F[("Persistent World Archive<br/>.rvworld · Chunked LOD · WAL")]
    E --> F

    D --> G["Custom CUDA 12.8 Rasterizer<br/>Metal / PyTorch Parity"]
    E --> G
    F --> G

    G --> H["Composition & Difix3D+ Refiner<br/>Sky · Mosaic · 1-Step Cleanup"]
    H --> I["Native 4K Videos<br/>Drive · Atlas · Dynamics · Evolution"]
    G --> J["Interactive 3D / 4D Viewer<br/>Direct Archived Splat View"]
    F --> K["Gaussian Splat Export<br/>Chunked .ply"]

    classDef store stroke:#7C3AED,stroke-width:2px
    classDef kernel stroke:#65A30D,stroke-width:2px
    classDef refiner stroke:#0D9488,stroke-width:2px

    class F store
    class E,G kernel
    class C,H refiner
```

- **Geometry:** Calibrated multi-camera imagery fused with LiDAR depth and learned depth completion (Depth Anything V2) in the validated Argoverse 2 pipeline.
- **Spatial Mapping:** Chunked static world storage with bounded VRAM residency, LOD management, and streaming export.
- **Dynamic Scenes:** Moving objects and ego motion are tracked independently from the static environment.
- **Historical Playback:** Checkpoint snapshots preserve original timestamps so earlier frames only expose geometry observed up to that point. Offline camera planning can frame around final map bounds without leaking future geometry into earlier frames.
- **Rendering & Refinement:** Custom JIT-compiled CUDA splat rasterization, Difix3D+ novel-view cleanup, and geometry-aware camera tours. Original capture videos are retained byte-for-byte during export.

## Installation

Run these commands from the repository root inside an activated Python environment.

**Requirements**

- Python 3.11 or newer.
- NVIDIA CUDA-capable GPU with a matching PyTorch CUDA build.
- CUDA Toolkit and a supported C++ compiler for the native extension (on Windows, install the MSVC C++ Build Tools).
- FFmpeg and FFprobe on `PATH`. Derived video export requires FFmpeg with `libx264` support.
- `s5cmd` on `PATH` if you plan to download Argoverse 2 logs with the built-in downloader.

Install PyTorch for your GPU first, then install KineticWorld:

```bash
python -m pip install -e ".[dev]"
```

Verify the setup:

```bash
python -m reality_view --help
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
ffmpeg -version
ffprobe -version
```

The native CUDA extension compiles automatically on first run. Datasets and pretrained weights are not bundled and must be downloaded separately from their original providers.

## Quick Start

### 1. Get a Sensor Sequence

Download an Argoverse 2 Sensor Dataset log. Replace `LOG_ID` with a valid log UUID and match its dataset split.

```bash
python -m reality_view download-av2 --log-id LOG_ID --split val --output data/av2
```

If the log is already on disk, point directly to its directory. A complete log needs synchronized camera frames, calibration, and ego poses. The validated AV2 profile uses the LiDAR-assisted geometry path, so make sure your log includes LiDAR data and annotations.

### 2. Configure Native 4K Rendering

Generate a local 4K config from the 16 GB AV2 profile without modifying the checked-in template:

```bash
python -c "from pathlib import Path; import yaml; p=Path('configs/reality_view_av2_16g.yaml'); c=yaml.safe_load(p.read_text(encoding='utf-8')); c.update(render_w=3840, render_h=2160, record_wh=[3840,2160]); Path('configs/_tmp_capture_4k.yaml').write_text(yaml.safe_dump(c, sort_keys=False), encoding='utf-8')"
```

On GPUs with less memory, keep the default profile resolution or lower the render dimensions. Capture settings control the original recording resolution, while derived exports default to 3840 × 2160 and can be overridden independently with `--width`.

### 3. Reconstruct and Export

```bash
python -m reality_view export capture --config configs/_tmp_capture_4k.yaml --log-path data/av2/LOG_ID --output results --name drive_01
```

This runs reconstruction, writes the recording and world archive, renders all four views, and builds the gallery automatically. Open `results/index.html` to watch the exported videos without starting a server.

### 4. Explore the Reconstructed World

```bash
python -m reality_view export view --output results --port 8767 --open
```

This opens the local gallery at `http://127.0.0.1:8767/`. Click **Explore** on any card to launch the interactive 3D viewer, and keep the terminal process running while you browse.

| Control | Action |
| --- | --- |
| Left drag | Orbit and adjust elevation |
| Right drag or Shift + drag | Pan |
| Mouse wheel | Zoom |
| Timeline | Scrub through recorded timestamps |
| Space | Play or pause historical playback |
| Reset camera | Restore automatic camera framing |

## Output

```text
results/
├── index.html
├── export_status.json
└── drive_01/
    ├── Cinematic_World.mp4
    ├── Spatial_Atlas.mp4
    ├── Dynamic_Layers.mp4
    ├── 4D_Reconstruction.mp4
    ├── export_manifest.json
    ├── *.png
    ├── *_frames.json
    ├── run/
    └── world/
```

`run/` stores the capture config, source recording, and runtime metrics. `world/` holds the persistent reconstruction, including historical checkpoints and per-tick dynamic geometry. Per-frame JSON metadata logs source timestamps and virtual camera poses where applicable.

`export_manifest.json` records asset checksums and probed media properties. Existing source recordings are never upscaled or overwritten. Archive files use hard links by default where supported, or pass `--storage copy` to write standalone copies.

### Re-export an Existing World

Re-export a previous capture without running reconstruction again:

```bash
python -m reality_view export existing --run PATH_TO_RUN --world PATH_TO_WORLD --output results --name drive_02
```

Batch-export a folder of capture pairs (each containing `run/` and `world/`):

```bash
python -m reality_view export batch --data PATH_TO_CAPTURES --output results
```

Export the final static map as a standard Gaussian-splat PLY file:

```bash
python -m reality_view export-world --world results/drive_01/world --out drive_01.ply --chunked
```

## Validation

Tested on Windows with an NVIDIA GeForce RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128, and CUDA 12.8.

| Check | Result |
| --- | --- |
| Automated tests | 157 passed, 2 dataset/platform-dependent skipped |
| Native CUDA rasterization | Passed |
| Three-scene media exports | 12 video files verified |
| Native 4K end-to-end recording and export | All four videos verified at 3840 × 2160 in short capture test |
| 40-tick offline 4K reconstruction | 1.37 Hz processing throughput, 0 dropped ticks |
| Urban Corridor temporal showcase | 945 frames at 20 FPS (47.25 s) |

Run the test suite locally:

```bash
python -m pytest -q -ra
```

Source timeline cadence (20 Hz) and video playback rate are separate from reconstruction throughput. This high-quality pipeline is built for offline processing rather than real-time 4K capture. Map-tour coverage measures visible reference geometry rather than occluded points, and throughput scales with scene density, GPU memory, model choice, and output resolution.

## Project Structure

```text
configs/                   Capture configurations
src/reality_view/
  cli/                     Command-line interfaces
  data/                    Sensor-log loading and synchronization
  geometry/                Geometric operations
  reconstruction/          Depth and dynamic scene reconstruction
  mapping/                 Spatial storage and streaming
  rendering/               Splat rasterization and image composition
  native/                  CUDA extensions
  runtime/                 Capture orchestration and resource management
  export/                  Result export, camera planning, and interactive views
  evaluation/              Benchmarking and quality validation
  training/                Model preparation and training tools
tests/                     Regression and integration tests
tools/                     Supporting utilities
```

## License

See [LICENSE](https://www.google.com/search?q=LICENSE) for repository terms and required notices. Third-party datasets, pretrained weights, and libraries remain under their own licenses. Review [THIRD\_PARTY.md](https://www.google.com/search?q=THIRD_PARTY.md) before downloading assets, redistributing data, or publishing outputs.
