# Credits, attribution, and how to obtain external components

This project is a thin layer over several excellent open tools and models. It does
**not** bundle any of them. This file credits them and explains how to obtain the
ones you need to run the full set of examples, under their own licenses.

Please cite and respect the license of each component you use. Links and license
terms below were verified in June 2026; check each project for the latest terms.

---

## SMPL-X body model (required for the fitting reference)

The minimal fitting example (`examples/fit_smplx_basic.py`) fits the **SMPL-X**
parametric human body model to a scan. SMPL-X is created and licensed by the
**Max Planck Institute for Intelligent Systems**.

- **Website:** <https://smpl-x.is.tue.mpg.de/>
- **License:** "Software Copyright License for non-commercial scientific research
  purposes," held by the Max-Planck-Gesellschaft / MPI for Intelligent Systems.
  This is **not** an open-source license and the model files are **not**
  redistributable. Use is restricted to non-commercial scientific research,
  education, or artistic projects; commercial, pornographic, military, and
  surveillance use are explicitly prohibited.
  License text: <https://smpl-x.is.tue.mpg.de/modellicense.html>
  Commercial licensing is handled separately (see the website).
- **How to obtain:**
  1. Register for a free account at <https://smpl-x.is.tue.mpg.de/>
     (registration/login is **required** to download).
  2. Read and agree to the SMPL-X model license.
  3. From the **Downloads** section, download the model files (e.g. the SMPL-X
     v1.1 archive) and place them under a `smplx/` subfolder of a models directory
     (`models/smplx/SMPLX_NEUTRAL.npz`, etc.).
  4. Point the code at the **parent** `models/` directory (the loader appends
     `smplx/` itself) via the `SMPL_MODEL_PATH` environment variable, or the
     `--model-path` argument of `fit_smplx_basic.py`. See the README's
     "Obtaining the SMPL-X model" section for the exact layout.
- **Citation:**
  > Pavlakos, Choutas, Ghorbani, Bolkart, Osman, Tzionas, Black.
  > *Expressive Body Capture: 3D Hands, Face, and Body from a Single Image.*
  > CVPR 2019, pp. 10975–10985.

### `smplx` Python loader library

The model files above are loaded with the [`smplx`](https://github.com/vchoutas/smplx)
package (PyPI: `pip install smplx`) by Vassilis Choutas et al.

- **Repo:** <https://github.com/vchoutas/smplx>
- **License:** Note that this library is **also** released under the Max Planck
  "non-commercial scientific research purposes" license — *not* a permissive
  open-source (MIT/BSD/Apache) license. License:
  <https://github.com/vchoutas/smplx/blob/main/LICENSE>
- Installing it provides only the **code**; it contains no model data.

> Some SMPL-X tooling depends on [`chumpy`](https://github.com/mattloper/chumpy)
> (MIT). `patches/patch_chumpy.py` is a small compatibility shim for running it
> under newer NumPy.

---

## COLMAP (required for reconstruction)

Structure-from-motion and multi-view stereo are performed by **COLMAP**, which must
be installed separately and available on your `PATH`. This project only orchestrates
it.

- **Website:** <https://colmap.github.io/>
- **Repo:** <https://github.com/colmap/colmap>
- **License:** BSD 3-Clause, Copyright (c) ETH Zurich and UNC Chapel Hill. The
  license file is named `COPYING.txt`:
  <https://github.com/colmap/colmap/blob/main/COPYING.txt>
- **Install:** prebuilt binaries (Windows/macOS) from the GitHub releases, a
  package manager (`brew install colmap`, apt, conda, vcpkg), or build from source
  (<https://colmap.github.io/install.html>). A CUDA build is recommended for dense
  MVS.
- **Citations:**
  > Schönberger, Frahm. *Structure-from-Motion Revisited.* CVPR 2016.
  > Schönberger, Zheng, Pollefeys, Frahm. *Pixelwise View Selection for
  > Unstructured Multi-View Stereo.* ECCV 2016.

---

## SAM 3 (optional, for subject masking)

`preprocessing/mask_pipeline_sam3.py` uses Meta AI's **SAM 3** (Segment Anything 3,
released Nov 2025) for subject masks. The code imports the official `sam3` module.

- **Repo:** <https://github.com/facebookresearch/sam3>
- **Project:** <https://ai.meta.com/sam3/>
- **License:** Meta's custom **SAM License** (covers both code and model weights) —
  **not** Apache-2.0. It permits commercial use but adds attribution requirements,
  acceptable-use / export restrictions, an as-is disclaimer, and a
  litigation-termination clause. License:
  <https://github.com/facebookresearch/sam3/blob/main/LICENSE>
- **How to obtain:** there is **no `sam3` PyPI package** — install from source:
  ```bash
  git clone https://github.com/facebookresearch/sam3.git
  cd sam3 && pip install -e .
  ```
  Model checkpoints are **gated** on Hugging Face: request access at
  <https://huggingface.co/facebook/sam3>, accept the SAM License, then
  `huggingface-cli login` before downloading.
- **Citation:**
  > Carion et al. (Meta SAM 3 Team). *SAM 3: Segment Anything with Concepts.*
  > arXiv:2511.16719, 2025.

> The earlier SAM 1 (<https://github.com/facebookresearch/segment-anything>,
> Apache-2.0; Kirillov et al., *Segment Anything*, ICCV 2023) and SAM 2
> (<https://github.com/facebookresearch/sam2>, Apache-2.0) are different releases
> with different licenses — this project targets SAM 3 specifically.

---

## FFmpeg (required for video frame extraction)

Frame extraction relies on **FFmpeg**, installed separately.

- **Website:** <https://ffmpeg.org/>
- **License:** LGPL-2.1-or-later by default; GPL-2.0-or-later when built with
  `--enable-gpl` (most distribution packages are GPL builds). Details:
  <https://ffmpeg.org/legal.html>

---

## Python libraries

| Library | Use | Homepage | License |
|---------|-----|----------|---------|
| [NumPy](https://numpy.org/) | numerics | numpy.org | BSD-3-Clause |
| [SciPy](https://scipy.org/) | KD-trees, transforms | scipy.org | BSD-3-Clause |
| [Open3D](https://www.open3d.org/) | mesh cleaning / IO | open3d.org | MIT |
| [trimesh](https://github.com/mikedh/trimesh) | mesh IO / geometry | github.com/mikedh/trimesh | MIT |
| [PyTorch](https://pytorch.org/) | optimization (fitting reference) | pytorch.org | BSD-3-Clause |
| [opencv-python](https://github.com/opencv/opencv-python) | image / video IO | github.com/opencv/opencv-python | wheel scripts MIT; OpenCV core Apache-2.0 |
| [Pillow](https://python-pillow.github.io/) | image IO | python-pillow.github.io | MIT-CMU (HPND family) |
| [Flask](https://flask.palletsprojects.com/) | viewer server | flask.palletsprojects.com | BSD-3-Clause |
| [Three.js](https://threejs.org/) | browser 3D rendering | threejs.org | MIT |
| [chumpy](https://github.com/mattloper/chumpy) | SMPL-X compat shim | github.com/mattloper/chumpy | MIT |

---

## This project

The orchestration and utility code in this repository is released under the MIT
license (see `LICENSE`) by Tim Reese. It is a small, openly-shared subset of a
larger 3D human capture pipeline; the advanced fitting, texture, rigging, and
motion-retargeting components are not part of this release.
