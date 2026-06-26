# scan-to-smplx

Open building blocks for **photogrammetry-based 3D human capture**: turn multi-view
video into a clean 3D mesh with COLMAP, then (optionally) register that mesh to the
SMPL-X body model.

This is a small, openly-shared subset of a larger pipeline. It focuses on the
foundational, reusable stages:

```
video ─▶ frames + camera metadata ─▶ (optional) subject masks ─▶ COLMAP
      ─▶ point-cloud / mesh cleanup ─▶ view in browser ─▶ (optional) basic SMPL-X fit
```

> The advanced fitting, texture baking, rigging, and motion-retargeting components
> of the full pipeline are **not** included in this release.

---

## What's here

```
scan_to_smplx/
├── preprocessing/        # Video → frames, camera metadata, SAM 3 subject masks
├── colmap/               # COLMAP reconstruction wrapper + config
│   └── tools/            #   point-cloud cleaning, camera init, PLY inspection
├── mesh_prep/            # Generic mesh cleaning / scaling / simplification + COLMAP parser
├── utils/                # Pure math: rotations, coordinate transforms, camera math
└── viewers/              # Browser PLY viewers (Flask + standalone HTML)
examples/
└── fit_smplx_basic.py    # Minimal COLMAP-scan → SMPL-X fitting reference
```

---

## Prerequisites

| Requirement | Needed for | Notes |
|-------------|-----------|-------|
| **Python 3.8+** | everything | 3.10+ recommended. SAM 3 masking needs 3.12+. |
| **COLMAP** | reconstruction | Must be on your `PATH`. A CUDA build is strongly recommended for dense MVS. |
| **FFmpeg** | video frame extraction | Any recent build. |
| **CUDA GPU** | dense COLMAP, SMPL-X fit, SAM 3 | CPU works for the fit reference but is slow; dense MVS effectively needs a GPU. |

### Install the external tools

**COLMAP** — <https://colmap.github.io/> · install guide: <https://colmap.github.io/install.html>

```bash
# Ubuntu/Debian
sudo apt install colmap
# macOS (Homebrew)
brew install colmap
# Windows / CUDA builds: prebuilt binaries from
#   https://github.com/colmap/colmap/releases
```

**FFmpeg** — <https://ffmpeg.org/> · downloads: <https://ffmpeg.org/download.html>

```bash
sudo apt install ffmpeg     # Ubuntu/Debian
brew install ffmpeg         # macOS
# Windows: https://www.gyan.dev/ffmpeg/builds/ or https://ffmpeg.org/download.html
```

Verify both are visible:

```bash
colmap --help
ffmpeg -version
```

---

## Installation

```bash
git clone https://github.com/treese41528/scan-to-smplx
cd scan-to-smplx
pip install -e .

# Optional extras:
pip install -e ".[viewer]"   # Flask PLY viewer (adds flask)
pip install -e ".[smplx]"    # basic SMPL-X fitting reference (adds smplx, torch)

# Recommended for contributors: install the git hook that blocks committing
# large/binary files (this repo is code only -- data and models live elsewhere):
bash scripts/install-hooks.sh
```

> **SMPL-X model files** are required for the fitting example and are **not**
> installed by pip — they are licensed separately and must be downloaded. See
> [Obtaining the SMPL-X model](#obtaining-the-smpl-x-model) below.

> **Subject masking** uses Meta AI's **SAM 3**, installed from source (there is no
> `sam3` PyPI package) and using gated weights — see
> [Obtaining SAM 3](#obtaining-sam-3-optional) below.

See [CREDITS.md](CREDITS.md) for full attribution, license terms, and citations for
every external component.

---

## Obtaining the SMPL-X model

The fitting example (`examples/fit_smplx_basic.py`) needs the **SMPL-X** body model.
SMPL-X is from the Max Planck Institute and is under a **non-commercial research
license** — the files cannot be redistributed, so you must download them yourself.

1. Register for a free account at **<https://smpl-x.is.tue.mpg.de/>**
   (registration/login is required to download).
2. Read and agree to the model license
   (<https://smpl-x.is.tue.mpg.de/modellicense.html>).
3. From the **Downloads** page, get the **SMPL-X v1.1** model archive and unpack it
   so the files sit in a `smplx/` subfolder of a models directory:

   ```
   models/
   └── smplx/
       ├── SMPLX_NEUTRAL.npz
       ├── SMPLX_MALE.npz
       └── SMPLX_FEMALE.npz
   ```

4. Point the code at the **parent** `models/` directory (the loader adds the
   `smplx/` part itself):

   ```bash
   export SMPL_MODEL_PATH=/absolute/path/to/models
   ```

   or pass `--model-path /absolute/path/to/models` to `fit_smplx_basic.py`.

You will also need the `smplx` Python loader (`pip install smplx`, included in the
`[smplx]` extra above). Note the loader library is *also* under the Max Planck
non-commercial license — see [CREDITS.md](CREDITS.md).

---

## Obtaining SAM 3 (optional)

Subject masking (step 3 below) uses **SAM 3** (Meta AI). It is **not** on PyPI and
its weights are gated:

```bash
# 1. Install from source (Python 3.12+, PyTorch 2.7+, CUDA 12.6+)
git clone https://github.com/facebookresearch/sam3.git
cd sam3 && pip install -e .

# 2. Request access to the gated weights, then authenticate:
#    https://huggingface.co/facebook/sam3   (accept the SAM License)
huggingface-cli login
```

SAM 3 is under Meta's custom **SAM License** (not Apache-2.0). Masking is optional —
COLMAP can reconstruct from unmasked frames, though masks improve subject isolation.
See [CREDITS.md](CREDITS.md).

---

## Quick start

### 1. Extract frames from video

```bash
extract-frames video.mov -o frames/ --fps 2
```

### 2. Extract camera metadata

```bash
extract-metadata video.mov -o metadata.json
# Output: focal_length_px, sensor dimensions, resolution, lens model
```

### 3. (Optional) Generate subject masks

```bash
python -m scan_to_smplx.preprocessing.mask_pipeline_sam3 \
    --input frames/ --prompt "person" --colmap_masks
```

### 4. Run COLMAP reconstruction

```bash
colmap-reconstruct \
    --workspace out/ \
    --images frames/ \
    --masks masks/ \
    --quality high
```

A YAML config template lives at `scan_to_smplx/colmap/configs/colmap_config.yaml`
and is heavily commented with quality presets and tuning guidance. Generate your
own copy with `colmap-reconstruct --generate-config my_config.yaml`.

### 5. Clean the dense point cloud

```bash
clean-pointcloud out/dense/fused.ply -o out/dense/fused_clean.ply \
    --method statistical --std 0.75
```

### 6. View results in the browser

```bash
# Flask viewer: auto-discovers PLY files in a COLMAP workspace
python -m scan_to_smplx.viewers.view_joint_ply --workspace out/
# open http://localhost:5007

# Or: standalone viewer (no server) for a single PLY or a frame_*.ply sequence
#   open scan_to_smplx/viewers/ply_sequence_viewer.html in a browser
```

### 7. (Optional) Fit SMPL-X to a cleaned scan

Requires the SMPL-X model files — see
[Obtaining the SMPL-X model](#obtaining-the-smpl-x-model).

```bash
export SMPL_MODEL_PATH=/absolute/path/to/models   # parent of the smplx/ folder
python examples/fit_smplx_basic.py \
    --scan out/dense/meshed-poisson.ply \
    --output ./fitted \
    --target-height 1.75
```

> `fit_smplx_basic.py` is a deliberately simple, single-stage reference. It shows
> how to register SMPL-X to a scan with a Chamfer loss, but omits the multi-stage
> schedule, pose priors, and robust colour mapping used in production. See the file
> header for details.

---

## Python API

```python
from scan_to_smplx.preprocessing import extract_metadata, get_video_info
from scan_to_smplx.colmap import ColmapConfig, run_pipeline
from scan_to_smplx.colmap.tools import load_ply, statistical_outlier_removal
from scan_to_smplx.mesh_prep import COLMAPReconstruction, MeshCleaner

info = extract_metadata("video.mov")

config = ColmapConfig(
    workspace="out/",
    images_dir="frames/",
    masks_dir="masks/",
    quality_preset="high",
)
run_pipeline(config)
```

---

## Pipeline stages

1. **Frame extraction** — frames from video, with rotation handling
2. **Metadata extraction** — camera intrinsics from EXIF / video metadata
3. **Masking** *(optional)* — subject isolation with SAM 3
4. **COLMAP reconstruction** — SfM (sparse) + MVS (dense)
5. **Point-cloud cleaning** — statistical outlier removal
6. **Meshing** — Poisson surface reconstruction
7. **Mesh prep** *(optional)* — cleaning / scaling / simplification
8. **SMPL-X fit** *(optional, reference)* — register the body model to a scan

---

## License

MIT for the code in this repository (see [LICENSE](LICENSE)). External models,
datasets, and tools (SMPL-X, COLMAP, SAM 3, FFmpeg, …) are covered by their own
licenses — see [CREDITS.md](CREDITS.md). In particular, **SMPL-X is
non-commercial** and **SAM 3 uses Meta's custom SAM License**. No model files or
capture data are included in this repository.
