#!/usr/bin/env python3
"""
init_colmap_camera.py — Generate COLMAP camera files from metadata JSON

Creates cameras.txt and optionally images.txt for COLMAP initialization
based on metadata extracted by extract_video_metadata.py.

Usage:
    python init_colmap_camera.py metadata.json --output_dir colmap_workspace/
    python init_colmap_camera.py metadata.json --frames_dir frames/ --output_dir colmap_workspace/

Camera Models:
    SIMPLE_PINHOLE: f, cx, cy (no distortion)
    SIMPLE_RADIAL:  f, cx, cy, k (one radial distortion)
    RADIAL:         f, cx, cy, k1, k2 (two radial distortion)
    OPENCV:         fx, fy, cx, cy, k1, k2, p1, p2 (full OpenCV model)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List


# COLMAP camera model IDs
CAMERA_MODELS = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
}


def estimate_focal_length(metadata: Dict[str, Any], width: int, height: int) -> tuple[float, str]:
    """Estimate focal length in pixels from metadata.
    
    Returns: (focal_pixels, source_description)
    """
    max_dim = max(width, height)
    
    # PRIORITY 1: Use actual EXIF focal length from metadata
    camera_info = metadata.get("camera", {})
    focal_35mm = camera_info.get("focal_length_35mm_equiv")
    
    if focal_35mm and focal_35mm > 0:
        focal_pixels = (focal_35mm / 35.0) * max_dim
        return focal_pixels, f"EXIF ({focal_35mm}mm equiv)"
    
    # PRIORITY 2: Use pre-computed estimate from metadata
    estimated = metadata.get("estimated_intrinsics", {})
    if estimated.get("estimated_focal_pixels"):
        source = estimated.get("source", "metadata")
        return estimated["estimated_focal_pixels"], source
    
    # PRIORITY 3: Fall back to device model
    model = camera_info.get("model", "")
    
    # Pro models have wider angle (24mm equiv), regular have 26mm
    if "Pro" in model:
        focal_35mm = 24
    else:
        focal_35mm = 26
    
    focal_pixels = (focal_35mm / 35.0) * max_dim
    return focal_pixels, f"device fallback ({focal_35mm}mm assumed - may be wrong if ultra-wide/telephoto used!)"


def generate_cameras_txt(
    width: int,
    height: int,
    focal: float,
    camera_model: str = "SIMPLE_RADIAL",
    camera_id: int = 1,
    k1: float = 0.0,
    k2: float = 0.0,
) -> str:
    """Generate COLMAP cameras.txt content."""
    
    cx = width / 2
    cy = height / 2
    
    model_id = CAMERA_MODELS.get(camera_model, 2)
    
    lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
        f"# Number of cameras: 1",
    ]
    
    if camera_model == "SIMPLE_PINHOLE":
        # f, cx, cy
        params = f"{focal:.6f} {cx:.6f} {cy:.6f}"
    elif camera_model == "PINHOLE":
        # fx, fy, cx, cy
        params = f"{focal:.6f} {focal:.6f} {cx:.6f} {cy:.6f}"
    elif camera_model == "SIMPLE_RADIAL":
        # f, cx, cy, k
        params = f"{focal:.6f} {cx:.6f} {cy:.6f} {k1:.6f}"
    elif camera_model == "RADIAL":
        # f, cx, cy, k1, k2
        params = f"{focal:.6f} {cx:.6f} {cy:.6f} {k1:.6f} {k2:.6f}"
    elif camera_model == "OPENCV":
        # fx, fy, cx, cy, k1, k2, p1, p2
        params = f"{focal:.6f} {focal:.6f} {cx:.6f} {cy:.6f} {k1:.6f} {k2:.6f} 0.0 0.0"
    else:
        raise ValueError(f"Unknown camera model: {camera_model}")
    
    lines.append(f"{camera_id} {camera_model} {width} {height} {params}")
    
    return "\n".join(lines) + "\n"


def generate_images_txt(
    frames_dir: Path,
    camera_id: int = 1,
) -> str:
    """Generate COLMAP images.txt with placeholder poses."""
    
    # Get list of frames
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frames = sorted([f for f in frames_dir.iterdir() if f.suffix.lower() in exts])
    
    if not frames:
        return ""
    
    lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
        f"# Number of images: {len(frames)}, mean observations per image: 0",
    ]
    
    # Identity quaternion (no rotation), zero translation
    # These are placeholders - COLMAP will estimate actual poses
    qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    tx, ty, tz = 0.0, 0.0, 0.0
    
    for idx, frame in enumerate(frames, start=1):
        image_id = idx
        lines.append(f"{image_id} {qw} {qx} {qy} {qz} {tx} {ty} {tz} {camera_id} {frame.name}")
        lines.append("")  # Empty line for POINTS2D (none initially)
    
    return "\n".join(lines) + "\n"


def generate_database_init_script(
    width: int,
    height: int,
    focal: float,
    camera_model: str,
    output_path: Path,
) -> str:
    """Generate Python script to initialize COLMAP database with camera."""
    
    cx = width / 2
    cy = height / 2
    
    script = f'''#!/usr/bin/env python3
"""Initialize COLMAP database with camera parameters."""

import sqlite3
import numpy as np
from pathlib import Path

def init_database(db_path: Path, images_dir: Path):
    """Initialize COLMAP database with camera and images."""
    
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    
    # Camera parameters
    width = {width}
    height = {height}
    focal = {focal:.6f}
    cx = {cx:.6f}
    cy = {cy:.6f}
    
    # Insert camera (model_id: 2 = SIMPLE_RADIAL)
    camera_params = np.array([focal, cx, cy, 0.0], dtype=np.float64)
    c.execute(
        "INSERT OR REPLACE INTO cameras (camera_id, model, width, height, params, prior_focal_length) VALUES (?, ?, ?, ?, ?, ?)",
        (1, 2, width, height, camera_params.tobytes(), 1)
    )
    
    # Insert images
    exts = {{".jpg", ".jpeg", ".png"}}
    frames = sorted([f for f in images_dir.iterdir() if f.suffix.lower() in exts])
    
    for idx, frame in enumerate(frames, start=1):
        c.execute(
            "INSERT OR REPLACE INTO images (image_id, name, camera_id) VALUES (?, ?, ?)",
            (idx, frame.name, 1)
        )
    
    conn.commit()
    conn.close()
    print(f"Initialized database with {{len(frames)}} images")

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python init_db.py database.db images_dir/")
        sys.exit(1)
    
    init_database(Path(sys.argv[1]), Path(sys.argv[2]))
'''
    
    return script


def main():
    parser = argparse.ArgumentParser(
        description="Generate COLMAP camera initialization files from metadata JSON",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # From metadata JSON (created by extract_video_metadata.py)
    python init_colmap_camera.py metadata.json --output_dir workspace/
    
    # With custom focal length
    python init_colmap_camera.py metadata.json --focal 1300 --output_dir workspace/
    
    # Generate images.txt from extracted frames
    python init_colmap_camera.py metadata.json --frames_dir frames/ --output_dir workspace/
"""
    )
    
    parser.add_argument("metadata", help="JSON metadata file (from extract_video_metadata.py)")
    parser.add_argument("--output_dir", "-o", required=True, help="Output directory for COLMAP files")
    parser.add_argument("--frames_dir", help="Directory with extracted frames (for images.txt)")
    parser.add_argument("--focal", type=float, help="Override focal length in pixels")
    parser.add_argument("--width", type=int, help="Override frame width")
    parser.add_argument("--height", type=int, help="Override frame height")
    parser.add_argument("--camera_model", default="SIMPLE_RADIAL",
                        choices=list(CAMERA_MODELS.keys()),
                        help="COLMAP camera model (default: SIMPLE_RADIAL)")
    parser.add_argument("--k1", type=float, default=0.0, help="Radial distortion k1")
    parser.add_argument("--k2", type=float, default=0.0, help="Radial distortion k2")
    
    args = parser.parse_args()
    
    # Load metadata JSON
    metadata_path = Path(args.metadata)
    if not metadata_path.exists():
        print(f"Error: Metadata file not found: {metadata_path}", file=sys.stderr)
        sys.exit(1)
    
    metadata = json.loads(metadata_path.read_text())
    
    # Extract values from metadata
    video_info = metadata.get("video", {})
    camera_info = metadata.get("camera", {})
    
    width = video_info.get("frame_width", 0)
    height = video_info.get("frame_height", 0)
    model = camera_info.get("model", "")
    focal_35mm = camera_info.get("focal_length_35mm_equiv")
    lens_model = camera_info.get("lens_model", "")
    
    # Apply overrides
    if args.width:
        width = args.width
    if args.height:
        height = args.height
    
    if not width or not height:
        print("Error: Could not determine frame dimensions from metadata", file=sys.stderr)
        sys.exit(1)
    
    # Determine focal length (priority: CLI override > EXIF > metadata estimate > compute)
    if args.focal:
        focal = args.focal
        focal_source = "CLI override"
    else:
        focal, focal_source = estimate_focal_length(metadata, width, height)
    
    print(f"Using focal length: {focal:.1f} pixels ({focal_source})")
    
    if focal_35mm:
        print(f"  35mm equivalent: {focal_35mm}mm")
    if lens_model:
        print(f"  Lens: {lens_model}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate cameras.txt
    cameras_txt = generate_cameras_txt(
        width, height, focal,
        camera_model=args.camera_model,
        k1=args.k1, k2=args.k2
    )
    
    cameras_path = output_dir / "cameras.txt"
    cameras_path.write_text(cameras_txt)
    print(f"Created: {cameras_path}")
    
    # Generate images.txt if frames directory provided
    if args.frames_dir:
        frames_dir = Path(args.frames_dir)
        if frames_dir.exists():
            images_txt = generate_images_txt(frames_dir)
            if images_txt:
                images_path = output_dir / "images.txt"
                images_path.write_text(images_txt)
                print(f"Created: {images_path}")
    
    # Generate empty points3D.txt
    points3d_path = output_dir / "points3D.txt"
    points3d_path.write_text("# 3D point list (empty - will be populated by COLMAP)\n")
    print(f"Created: {points3d_path}")
    
    # Generate database init script
    init_script = generate_database_init_script(
        width, height, focal, args.camera_model, output_dir
    )
    init_script_path = output_dir / "init_colmap_db.py"
    init_script_path.write_text(init_script)
    print(f"Created: {init_script_path}")
    
    # Print summary
    print(f"\n📷 Camera parameters:")
    print(f"   Model:        {args.camera_model}")
    print(f"   Resolution:   {width} × {height}")
    print(f"   Focal length: {focal:.1f} px")
    print(f"   Principal pt: ({width/2:.1f}, {height/2:.1f})")
    
    print(f"\n📁 COLMAP workspace: {output_dir}/")
    print(f"   ├── cameras.txt")
    if args.frames_dir:
        print(f"   ├── images.txt")
    print(f"   ├── points3D.txt")
    print(f"   └── init_colmap_db.py")
    
    print(f"\n💡 Next steps:")
    print(f"   1. Extract frames (handle rotation if needed):")
    print(f"      ffmpeg -i video.mov -vf 'transpose=1' -q:v 2 frames/frame_%04d.jpg")
    print(f"   2. Run COLMAP feature extraction:")
    print(f"      colmap feature_extractor --database_path {output_dir}/database.db --image_path frames/")
    print(f"   3. Run COLMAP matching and reconstruction:")
    print(f"      colmap exhaustive_matcher --database_path {output_dir}/database.db")
    print(f"      colmap mapper --database_path {output_dir}/database.db --image_path frames/ --output_path {output_dir}/sparse")


if __name__ == "__main__":
    main()