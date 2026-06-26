#!/usr/bin/env python3
"""
Minimal reference: fit the SMPL-X body model to a COLMAP-reconstructed scan.

This is a deliberately simple, single-stage example meant to show the *shape* of
the problem -- how to register a parametric body model to an unstructured scan
mesh -- not to be a production fitter.

What it does:
    1. Load a scan mesh (.ply), e.g. a cleaned COLMAP/Poisson reconstruction.
    2. Initialise a rough alignment: rotate from the scan's coordinate convention
       into SMPL-X's, and scale by the ratio of heights.
    3. Optimise SMPL-X parameters (betas, body pose, global orientation,
       translation, and a global scale) with Adam against a bidirectional
       Chamfer distance to the scan.
    4. Transfer per-vertex colour from the scan by nearest neighbour.
    5. Save the fitted mesh + parameters.

What it deliberately does NOT include (these are part of the full, non-released
pipeline and make a real difference to quality):
    - A multi-stage optimisation schedule (which parameters to unlock when, with
      tuned per-stage learning rates / iteration counts / loss weights).
    - Pose-preset initialisation and pose/shape priors that keep the fit from
      collapsing into bad local minima.
    - Robust, temporally-consistent "persistent" colour mapping (here we use a
      plain per-vertex nearest-neighbour transfer, which is good enough for a
      single static fit but not for animation).
    - Custom objective terms (edge / normal / Laplacian regularisers, etc.).

Requirements:
    pip install torch smplx trimesh scipy numpy
    The SMPL-X body model files are NOT included -- download them separately
    (see CREDITS.md) and point --model-path at the directory that contains them.

Example:
    python fit_smplx_basic.py \\
        --scan scan.ply \\
        --output ./fitted \\
        --model-path "$SMPL_MODEL_PATH" \\
        --target-height 1.75 \\
        --gender neutral
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    sys.exit("PyTorch is required: pip install torch")

try:
    import trimesh
except ImportError:
    sys.exit("trimesh is required: pip install trimesh")

try:
    import smplx as smplx_lib
except ImportError:
    sys.exit("smplx is required: pip install smplx")

from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


# ---------------------------------------------------------------------------
# Coordinate convention
# ---------------------------------------------------------------------------
# SMPL-X is Y-up with the body facing +Z. COLMAP/OpenCV reconstructions are
# typically Y-down, Z-forward. This rotation maps a COLMAP-convention scan into
# the SMPL-X convention so the initial alignment is roughly upright.
def colmap_to_smplx_rotation() -> np.ndarray:
    flip = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)   # Y/Z flip
    spin = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.float32)   # 180 deg about Y
    return spin @ flip


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def chamfer_distance(a: torch.Tensor, b: torch.Tensor, max_points: int = 4000) -> torch.Tensor:
    """Bidirectional Chamfer distance between two (N,3)/(M,3) point sets.

    Points are randomly subsampled to keep the pairwise distance matrix small.
    """
    def subsample(x):
        if x.shape[0] > max_points:
            idx = torch.randperm(x.shape[0], device=x.device)[:max_points]
            return x[idx]
        return x

    a_s, b_s = subsample(a), subsample(b)
    d = torch.cdist(a_s, b_s)              # (Na, Nb)
    a_to_b = d.min(dim=1)[0].mean()
    b_to_a = d.min(dim=0)[0].mean()
    return a_to_b + b_to_a


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def fit(scan_path, output_dir, model_path, gender, target_height,
        num_betas, iterations, lr, device):

    device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Load scan ---------------------------------------------------------
    scan = trimesh.load(str(scan_path))
    scan_np = np.asarray(scan.vertices, dtype=np.float32)
    scan_verts = torch.tensor(scan_np, device=device)
    if hasattr(scan.visual, "vertex_colors") and scan.visual.vertex_colors is not None:
        scan_colors = np.asarray(scan.visual.vertex_colors)[:, :3].astype(np.float32) / 255.0
    else:
        scan_colors = np.full((len(scan_np), 3), 0.7, dtype=np.float32)
    print(f"Loaded scan: {len(scan_np):,} vertices")

    # --- Load SMPL-X -------------------------------------------------------
    model = smplx_lib.create(
        model_path=str(model_path),
        model_type="smplx",
        gender=gender,
        use_pca=False,
        num_betas=num_betas,
        dtype=torch.float32,
    ).to(device)

    # --- Initial alignment -------------------------------------------------
    R = colmap_to_smplx_rotation()
    global_orient = torch.tensor(
        Rotation.from_matrix(R).as_rotvec(), dtype=torch.float32, device=device
    ).reshape(1, 3)

    scan_height = float(scan_np[:, 1].max() - scan_np[:, 1].min())
    init_scale = target_height / max(abs(scan_height), 0.1)
    center = torch.tensor(scan_np.mean(axis=0), dtype=torch.float32, device=device).reshape(1, 3)
    print(f"Scan height {scan_height:.3f} -> target {target_height:.3f} (scale {init_scale:.4f})")

    # --- Optimisable parameters -------------------------------------------
    params = {
        "betas": torch.zeros(1, num_betas, device=device, requires_grad=True),
        "body_pose": torch.zeros(1, 63, device=device, requires_grad=True),
        "global_orient": global_orient.clone().requires_grad_(True),
        "transl": center.clone().requires_grad_(True),
        "scale": torch.tensor([init_scale], device=device, requires_grad=True),
    }
    optimizer = torch.optim.Adam(list(params.values()), lr=lr)

    # --- Single-stage optimisation ----------------------------------------
    # NOTE: A production fitter would run several stages here, unlocking shape
    # then pose with different learning rates and adding priors. This single
    # joint Adam loop is intentionally the simplest thing that works.
    for it in range(iterations):
        optimizer.zero_grad()
        out = model(
            betas=params["betas"],
            body_pose=params["body_pose"],
            global_orient=params["global_orient"],
            transl=params["transl"],
            return_verts=True,
        )
        smplx_verts = out.vertices[0] * params["scale"]
        loss = chamfer_distance(smplx_verts, scan_verts)
        loss += 1e-3 * (params["betas"] ** 2).mean()      # mild shape regulariser
        loss.backward()
        optimizer.step()
        if it % 50 == 0 or it == iterations - 1:
            print(f"  iter {it:4d}  chamfer+reg loss {loss.item():.6f}")

    # --- Final mesh + colour ----------------------------------------------
    with torch.no_grad():
        out = model(
            betas=params["betas"],
            body_pose=params["body_pose"],
            global_orient=params["global_orient"],
            transl=params["transl"],
            return_verts=True,
        )
        fitted = (out.vertices[0] * params["scale"]).cpu().numpy()
    faces = model.faces

    # Nearest-neighbour colour transfer (simple; no temporal consistency).
    tree = cKDTree(scan_np)
    _, nn = tree.query(fitted, k=1)
    fitted_colors = (scan_colors[nn] * 255).astype(np.uint8)

    # --- Fit quality -------------------------------------------------------
    dists, _ = cKDTree(fitted).query(scan_np, k=1)
    print(
        f"Fit error (scan->fit):  mean {dists.mean()*1000:.1f}mm  "
        f"median {np.median(dists)*1000:.1f}mm  p95 {np.percentile(dists,95)*1000:.1f}mm"
    )

    # --- Save --------------------------------------------------------------
    mesh = trimesh.Trimesh(vertices=fitted, faces=faces, vertex_colors=fitted_colors)
    mesh_out = output_dir / "fitted_smplx.ply"
    mesh.export(mesh_out)
    params_out = output_dir / "smplx_parameters.pt"
    torch.save({k: v.detach().cpu() for k, v in params.items()}
               | {"gender": gender, "target_height": target_height}, params_out)
    print(f"Saved: {mesh_out}")
    print(f"Saved: {params_out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scan", required=True, type=Path, help="Input scan mesh (.ply)")
    p.add_argument("--output", default="./fitted", type=Path, help="Output directory")
    p.add_argument("--model-path", default=os.environ.get("SMPL_MODEL_PATH"),
                   help="Directory with SMPL-X model files (or set $SMPL_MODEL_PATH)")
    p.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
    p.add_argument("--target-height", type=float, default=1.72, help="Subject height in metres")
    p.add_argument("--num-betas", type=int, default=10)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()

    if not args.model_path:
        sys.exit(
            "SMPL-X model path not set. Pass --model-path or set $SMPL_MODEL_PATH.\n"
            "The SMPL-X body model is licensed separately and is not bundled here -- "
            "see CREDITS.md for how to obtain it."
        )
    if not Path(args.model_path).exists():
        sys.exit(f"SMPL-X model path does not exist: {args.model_path}")

    fit(args.scan, args.output, args.model_path, args.gender, args.target_height,
        args.num_betas, args.iterations, args.lr, args.device)


if __name__ == "__main__":
    main()
