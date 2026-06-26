#!/usr/bin/env python3
"""
run_colmap_reconstruction.py — Full COLMAP reconstruction pipeline

Runs complete COLMAP reconstruction with:
- Camera initialization from metadata
- Mask support for background removal
- Detailed statistics reporting
- Config file + CLI override support

Usage:
    # With config file
    python run_colmap_reconstruction.py --config config.yaml
    
    # With CLI parameters
    python run_colmap_reconstruction.py \\
        --workspace data/Project/colmap_workspace \\
        --images data/Project/frames \\
        --masks data/Project/masks \\
        --quality high
    
    # Override config with CLI
    python run_colmap_reconstruction.py --config config.yaml --max_features 16384

Mask workflow:
    --masks: Binary masks (white=keep, black=ignore) named as image.jpg.png
        Used at two stages:
        1. Feature extraction (--ImageReader.mask_path) - suppress features in background regions
        2. Stereo fusion (--StereoFusion.mask_path) - filter fused point cloud to subject only
        
    Note: COLMAP does not use masks in patch_match_stereo.
    
    Important: For stereo_fusion, masks should ideally correspond to undistorted images.
    If distortion is significant, generate masks from dense/images/ after undistortion,
    or undistort your masks using the camera model.

Requirements:
    - COLMAP installed and in PATH
    - pip install pyyaml
"""

import argparse
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class ColmapConfig:
    """COLMAP reconstruction configuration."""
    
    # Paths
    workspace: str = ""
    images_dir: str = ""
    masks_dir: str = ""  # Optional: for background masking (feature extraction + fusion)
    camera_init: str = ""  # Optional: cameras.txt for initialization
    image_list: str = ""  # Optional: file listing images to process (one per line)
    
    # Camera model
    camera_model: str = "OPENCV"  # SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL, OPENCV
    single_camera: bool = True  # All images share same camera
    
    # Feature extraction
    max_features: int = 8192
    first_octave: int = -1  # -1 for upsampling
    num_octaves: int = 4
    octave_resolution: int = 3
    peak_threshold: float = 0.0066667
    edge_threshold: float = 10.0
    # DSP-SIFT: More discriminative features (recommended by COLMAP FAQ)
    estimate_affine_shape: bool = False  # Must be True for domain_size_pooling
    domain_size_pooling: bool = False    # DSP-SIFT - more matches
    
    # Matching
    matching_type: str = "sequential"  # sequential, exhaustive, vocab_tree
    sequential_overlap: int = 15
    sequential_quadratic_overlap: bool = True
    exhaustive_block_size: int = 50
    guided_matching: bool = False
    
    # Mapper
    mapper_ba_global_max_num_iterations: int = 50
    mapper_ba_global_max_refinements: int = 5
    mapper_min_num_matches: int = 15
    mapper_init_min_num_inliers: int = 100
    mapper_abs_pose_min_num_inliers: int = 30
    mapper_filter_max_reproj_error: float = 4.0
    mapper_filter_min_tri_angle: float = 1.5
    
    # Dense reconstruction
    run_dense: bool = True
    patch_match_window_radius: int = 5
    patch_match_num_samples: int = 15
    patch_match_num_iterations: int = 5
    patch_match_geom_consistency: bool = True
    # For weakly textured surfaces (skin, smooth surfaces): lower filter_min_ncc
    # Default is ~0.1, try 0.05-0.1 for weak textures (COLMAP FAQ)
    patch_match_filter_min_ncc: float = 0.1
    patch_match_max_image_size: int = -1  # -1 = no resize (use full resolution)
    
    # Fusion
    fusion_min_num_pixels: int = 3
    fusion_max_reproj_error: float = 2.0
    fusion_max_depth_error: float = 0.01
    fusion_max_normal_error: float = 10.0
    
    # Point cloud cleaning
    run_cleaning: bool = True
    cleaning_method: str = "statistical"  # statistical, bbox, cluster, or comma-separated
    cleaning_neighbors: int = 30
    cleaning_std: float = 0.75
    cleaning_estimate_normals: bool = True  # Estimate normals if missing
    
    # Meshing
    run_meshing: bool = True
    poisson_depth: int = 11
    poisson_trim: float = 7.0
    
    # Output
    verbose: bool = True
    quality_preset: str = "high"  # low, medium, high, extreme
    
    def apply_quality_preset(self):
        """Apply quality preset settings."""
        if self.quality_preset == "low":
            self.max_features = 4096
            self.sequential_overlap = 10
            self.patch_match_num_iterations = 3
            self.patch_match_window_radius = 5
            self.poisson_depth = 9
            self.estimate_affine_shape = False
            self.domain_size_pooling = False
        elif self.quality_preset == "medium":
            self.max_features = 8192
            self.sequential_overlap = 15
            self.patch_match_num_iterations = 5
            self.patch_match_window_radius = 5
            self.poisson_depth = 10
            self.estimate_affine_shape = False
            self.domain_size_pooling = False
        elif self.quality_preset == "high":
            self.max_features = 8192
            self.sequential_overlap = 15
            self.patch_match_num_iterations = 5
            self.patch_match_window_radius = 5
            self.poisson_depth = 11
            # DSP-SIFT: More discriminative features (COLMAP FAQ recommendation)
            self.estimate_affine_shape = True
            self.domain_size_pooling = True
            # Slightly lower NCC threshold for skin/weakly textured surfaces
            self.patch_match_filter_min_ncc = 0.1
        elif self.quality_preset == "extreme":
            self.max_features = 16384
            self.sequential_overlap = 20
            self.patch_match_num_iterations = 7
            self.patch_match_window_radius = 7  # Larger window for better coverage
            self.poisson_depth = 12
            # DSP-SIFT: More discriminative features (COLMAP FAQ recommendation)
            self.estimate_affine_shape = True
            self.domain_size_pooling = True
            # Lower NCC threshold for skin/weakly textured surfaces (FAQ)
            self.patch_match_filter_min_ncc = 0.05


def load_config(config_path: Path) -> ColmapConfig:
    """Load configuration from YAML or JSON file."""
    config = ColmapConfig()
    
    if not config_path.exists():
        return config
    
    text = config_path.read_text()
    
    if config_path.suffix in ['.yaml', '.yml']:
        if not YAML_AVAILABLE:
            print("Warning: PyYAML not installed, cannot load YAML config")
            return config
        data = yaml.safe_load(text)
    else:
        data = json.loads(text)
    
    if data:
        for key, value in data.items():
            if hasattr(config, key):
                setattr(config, key, value)
    
    return config


def save_default_config(output_path: Path):
    """Save default configuration as template."""
    config = ColmapConfig()
    
    if output_path.suffix in ['.yaml', '.yml']:
        if YAML_AVAILABLE:
            output_path.write_text(yaml.dump(asdict(config), default_flow_style=False, sort_keys=False))
        else:
            print("PyYAML not installed, saving as JSON")
            output_path = output_path.with_suffix('.json')
            output_path.write_text(json.dumps(asdict(config), indent=2))
    else:
        output_path.write_text(json.dumps(asdict(config), indent=2))
    
    print(f"Saved default config: {output_path}")


# ============================================================================
# Statistics & Reporting
# ============================================================================

class StatsTracker:
    """Track and report reconstruction statistics."""
    
    def __init__(self, workspace: Path):
        self.workspace = workspace
        self.stats = {
            "start_time": datetime.now().isoformat(),
            "stages": {},
        }
        self.stage_times = {}
    
    def start_stage(self, name: str):
        """Start timing a stage."""
        self.stage_times[name] = time.time()
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
    
    def end_stage(self, name: str, stats: Dict[str, Any] = None):
        """End timing and record stats."""
        elapsed = time.time() - self.stage_times.get(name, time.time())
        
        stage_data = {
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_human": format_duration(elapsed),
        }
        if stats:
            stage_data.update(stats)
        
        self.stats["stages"][name] = stage_data
        
        print(f"\n  ✓ {name} complete ({format_duration(elapsed)})")
        if stats:
            for key, value in stats.items():
                print(f"    {key}: {value}")
    
    def save(self):
        """Save stats to JSON."""
        self.stats["end_time"] = datetime.now().isoformat()
        
        # Calculate total time
        start = datetime.fromisoformat(self.stats["start_time"])
        end = datetime.fromisoformat(self.stats["end_time"])
        total_seconds = (end - start).total_seconds()
        self.stats["total_time"] = format_duration(total_seconds)
        
        output_path = self.workspace / "reconstruction_stats.json"
        output_path.write_text(json.dumps(self.stats, indent=2))
        print(f"\n📊 Stats saved: {output_path}")


def format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{mins}m {secs}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def get_database_stats(db_path: Path) -> Dict[str, Any]:
    """Extract statistics from COLMAP database."""
    if not db_path.exists():
        return {}
    
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    
    stats = {}
    
    try:
        # Count images
        c.execute("SELECT COUNT(*) FROM images")
        stats["num_images"] = c.fetchone()[0]
        
        # Count cameras
        c.execute("SELECT COUNT(*) FROM cameras")
        stats["num_cameras"] = c.fetchone()[0]
        
        # Count keypoints
        c.execute("SELECT COUNT(*), SUM(rows) FROM keypoints")
        row = c.fetchone()
        stats["images_with_keypoints"] = row[0] if row[0] else 0
        stats["total_keypoints"] = row[1] if row[1] else 0
        
        if stats["images_with_keypoints"] > 0:
            stats["avg_keypoints_per_image"] = round(
                stats["total_keypoints"] / stats["images_with_keypoints"], 1
            )
        
        # Count matches
        c.execute("SELECT COUNT(*), SUM(rows) FROM matches")
        row = c.fetchone()
        stats["num_image_pairs"] = row[0] if row[0] else 0
        stats["total_matches"] = row[1] if row[1] else 0
        
        if stats["num_image_pairs"] > 0:
            stats["avg_matches_per_pair"] = round(
                stats["total_matches"] / stats["num_image_pairs"], 1
            )
        
        # Count two-view geometries (verified matches)
        c.execute("SELECT COUNT(*), SUM(rows) FROM two_view_geometries WHERE rows > 0")
        row = c.fetchone()
        stats["verified_pairs"] = row[0] if row[0] else 0
        stats["verified_matches"] = row[1] if row[1] else 0
        
    except Exception as e:
        stats["error"] = str(e)
    finally:
        conn.close()
    
    return stats


def get_sparse_model_stats(model_path: Path) -> Dict[str, Any]:
    """Extract statistics from sparse reconstruction."""
    stats = {}
    
    # Check for binary or text format
    cameras_bin = model_path / "cameras.bin"
    cameras_txt = model_path / "cameras.txt"
    images_bin = model_path / "images.bin"
    images_txt = model_path / "images.txt"
    points_bin = model_path / "points3D.bin"
    points_txt = model_path / "points3D.txt"
    
    # Count registered images from images.txt/bin
    if images_txt.exists():
        text = images_txt.read_text()
        # Count non-comment, non-empty lines (every 2 lines = 1 image)
        lines = [l for l in text.strip().split('\n') if l and not l.startswith('#')]
        stats["registered_images"] = len(lines) // 2
    elif images_bin.exists():
        # Binary format - would need to parse
        stats["registered_images"] = "binary (check COLMAP GUI)"
    
    # Count 3D points from points3D.txt/bin
    if points_txt.exists():
        text = points_txt.read_text()
        lines = [l for l in text.strip().split('\n') if l and not l.startswith('#')]
        stats["num_3d_points"] = len(lines)
        
        # Sample some lines to get average track length
        if lines:
            track_lengths = []
            for line in lines[:1000]:  # Sample first 1000
                parts = line.split()
                if len(parts) > 8:
                    # Format: POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)
                    num_tracks = (len(parts) - 8) // 2
                    track_lengths.append(num_tracks)
            if track_lengths:
                stats["avg_track_length"] = round(sum(track_lengths) / len(track_lengths), 2)
                stats["max_track_length"] = max(track_lengths)
    elif points_bin.exists():
        stats["num_3d_points"] = "binary (check COLMAP GUI)"
    
    # Get reprojection error if available
    # This would require parsing the model more thoroughly
    
    return stats


def get_dense_stats(workspace: Path) -> Dict[str, Any]:
    """Get statistics from dense reconstruction."""
    stats = {}
    
    fused_ply = workspace / "dense" / "fused.ply"
    meshed_ply = workspace / "dense" / "meshed-poisson.ply"
    
    if fused_ply.exists():
        stats["fused_ply_size_mb"] = round(fused_ply.stat().st_size / 1024 / 1024, 2)
        # Count vertices (rough estimate from file size, ~15 bytes per point)
        stats["fused_points_estimate"] = int(fused_ply.stat().st_size / 15)
    
    if meshed_ply.exists():
        stats["mesh_ply_size_mb"] = round(meshed_ply.stat().st_size / 1024 / 1024, 2)
        # Try to read header for vertex/face count
        try:
            with open(meshed_ply, 'rb') as f:
                header = b""
                while b"end_header" not in header:
                    header += f.read(1024)
                header = header.decode('ascii', errors='ignore')
                
                # Parse vertex count
                match = re.search(r'element vertex (\d+)', header)
                if match:
                    stats["mesh_vertices"] = int(match.group(1))
                
                # Parse face count
                match = re.search(r'element face (\d+)', header)
                if match:
                    stats["mesh_faces"] = int(match.group(1))
        except:
            pass
    
    return stats


# ============================================================================
# COLMAP Commands
# ============================================================================

def run_command(cmd: List[str], desc: str = "", verbose: bool = True, stream: bool = True) -> Tuple[bool, str]:
    """Run a command with optional real-time output streaming."""
    if verbose:
        print(f"\n  → {desc or ' '.join(cmd[:3])}")
        print(f"    Command: {' '.join(cmd)}")
        print()
    
    try:
        if stream:
            # Stream output in real-time
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,  # Line buffered
            )
            
            output_lines = []
            for line in process.stdout:
                print(f"    {line}", end='')
                output_lines.append(line)
            
            process.wait()
            
            if process.returncode != 0:
                print(f"\n  ✗ Command failed with return code {process.returncode}")
                return False, ''.join(output_lines)
            
            return True, ''.join(output_lines)
        else:
            # Capture output (for quiet mode)
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=7200  # 2 hour timeout
            )
            
            if result.returncode != 0:
                print(f"\n  ✗ Command failed!")
                print(f"    STDERR: {result.stderr[:1000]}")
                return False, result.stderr
            
            return True, result.stdout
        
    except subprocess.TimeoutExpired:
        print(f"\n  ✗ Command timed out!")
        return False, "Timeout"
    except Exception as e:
        print(f"\n  ✗ Exception: {e}")
        return False, str(e)


def check_colmap_available() -> bool:
    """Check if COLMAP is available."""
    try:
        result = subprocess.run(["colmap", "--help"], capture_output=True, text=True)
        return result.returncode == 0
    except FileNotFoundError:
        return False


# ============================================================================
# Pipeline Stages
# ============================================================================

def stage_feature_extraction(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP feature extraction.
    
    WHAT THIS DOES:
    Detects distinctive visual features (keypoints) in each image using SIFT
    (Scale-Invariant Feature Transform). Each keypoint gets a 128-dimensional
    descriptor encoding the local image patch around it.
    
    These features are:
    - Scale invariant: detected at multiple resolutions (octaves)
    - Rotation invariant: descriptor is orientation-normalized
    - Distinctive: high contrast corners, blobs, edges
    
    With masks enabled (--ImageReader.mask_path), features are only extracted
    where mask pixels are white (nonzero), suppressing background clutter.
    
    OUTPUT: database.db containing:
    - keypoints table: (x, y, scale, orientation) per image
    - descriptors table: 128-dim SIFT vectors per keypoint
    
    QUALITY METRICS:
    - 500-2000 keypoints/image is typical for textured subjects
    - <500 suggests poor texture, bad lighting, or over-aggressive masking
    - >5000 may slow matching without much benefit
    """
    stats.start_stage("Feature Extraction")
    
    database_path = workspace / "database.db"
    images_path = Path(config.images_dir)
    
    cmd = [
        "colmap", "feature_extractor",
        "--database_path", str(database_path),
        "--image_path", str(images_path),
        "--ImageReader.camera_model", config.camera_model,
        "--ImageReader.single_camera", "1" if config.single_camera else "0",
        "--SiftExtraction.max_num_features", str(config.max_features),
        "--SiftExtraction.first_octave", str(config.first_octave),
        "--SiftExtraction.num_octaves", str(config.num_octaves),
        "--SiftExtraction.octave_resolution", str(config.octave_resolution),
        "--SiftExtraction.peak_threshold", str(config.peak_threshold),
        "--SiftExtraction.edge_threshold", str(config.edge_threshold),
        # DSP-SIFT: More discriminative features, more matches (COLMAP FAQ)
        "--SiftExtraction.estimate_affine_shape", "1" if config.estimate_affine_shape else "0",
        "--SiftExtraction.domain_size_pooling", "1" if config.domain_size_pooling else "0",
    ]
    
    # Add mask path if specified
    if config.masks_dir and Path(config.masks_dir).exists():
        cmd.extend(["--ImageReader.mask_path", config.masks_dir])
        print(f"  Using masks from: {config.masks_dir}")
    
    # Add image list if specified (to avoid processing subdirectories)
    if config.image_list and Path(config.image_list).exists():
        cmd.extend(["--image_list_path", config.image_list])
        print(f"  Using image list: {config.image_list}")
    
    # Add camera initialization if specified
    if config.camera_init and Path(config.camera_init).exists():
        # Parse cameras.txt to get initial params
        camera_params = parse_cameras_txt(Path(config.camera_init))
        if camera_params:
            cmd.extend(["--ImageReader.camera_params", camera_params])
            print(f"  Using camera init: {camera_params}")
    
    success, output = run_command(cmd, "Extracting SIFT features", config.verbose, stream=config.verbose)
    
    if success:
        db_stats = get_database_stats(database_path)
        stats.end_stage("Feature Extraction", db_stats)
        
        # Quality check
        avg_kp = db_stats.get("avg_keypoints_per_image", 0)
        if avg_kp < 500:
            print(f"\n  ⚠️  Warning: Low feature count ({avg_kp:.0f}/image)")
            print(f"      Consider: better lighting, more texture, higher max_features")
        elif avg_kp > 2000:
            print(f"\n  ✓ Good feature count: {avg_kp:.0f}/image")
    
    return success


def parse_cameras_txt(cameras_path: Path) -> Optional[str]:
    """Parse cameras.txt and return camera params string for COLMAP."""
    try:
        text = cameras_path.read_text()
        for line in text.strip().split('\n'):
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 5:
                # Format: CAMERA_ID MODEL WIDTH HEIGHT PARAMS...
                # Return just the params
                params = parts[4:]
                return ",".join(params)
    except Exception as e:
        print(f"  Warning: Could not parse {cameras_path}: {e}")
    return None


def stage_feature_matching(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP feature matching.
    
    WHAT THIS DOES:
    Finds corresponding features between image pairs by comparing SIFT descriptors.
    For each feature in image A, finds the most similar feature in image B using
    approximate nearest neighbor search, then verifies matches geometrically.
    
    MATCHING STRATEGIES:
    - Sequential: Only matches nearby frames (overlap=N means frame i matches 
      frames i±1, i±2, ..., i±N). Best for video sequences. O(N*overlap).
    - Exhaustive: Matches every pair of images. Best for unordered photos.
      O(N²) - slow for large datasets.
    - Vocab tree: Uses visual vocabulary to find likely matching pairs first.
      Good for large unordered collections.
    
    GEOMETRIC VERIFICATION:
    After descriptor matching, COLMAP estimates the fundamental matrix (F) or
    essential matrix (E) between pairs using RANSAC. Matches inconsistent with
    epipolar geometry are rejected as outliers.
    
    OUTPUT: database.db updated with:
    - matches table: raw descriptor matches per image pair
    - two_view_geometries table: geometrically verified matches + F/E matrices
    
    QUALITY METRICS:
    - 100-500 verified matches/pair is typical
    - <50 suggests insufficient overlap or texture
    - verified_pairs / total_pairs shows match success rate
    """
    stats.start_stage("Feature Matching")
    
    database_path = workspace / "database.db"
    
    if config.matching_type == "sequential":
        cmd = [
            "colmap", "sequential_matcher",
            "--database_path", str(database_path),
            "--SequentialMatching.overlap", str(config.sequential_overlap),
            "--SequentialMatching.quadratic_overlap", "1" if config.sequential_quadratic_overlap else "0",
        ]
    elif config.matching_type == "exhaustive":
        cmd = [
            "colmap", "exhaustive_matcher",
            "--database_path", str(database_path),
            "--ExhaustiveMatching.block_size", str(config.exhaustive_block_size),
        ]
    else:
        cmd = [
            "colmap", "vocab_tree_matcher",
            "--database_path", str(database_path),
        ]
    
    if config.guided_matching:
        cmd.extend(["--SiftMatching.guided_matching", "1"])
    
    success, output = run_command(cmd, f"Matching features ({config.matching_type})", config.verbose, stream=config.verbose)
    
    if success:
        db_stats = get_database_stats(database_path)
        match_stats = {
            "matching_type": config.matching_type,
            "verified_pairs": db_stats.get("verified_pairs", 0),
            "verified_matches": db_stats.get("verified_matches", 0),
            "avg_matches_per_pair": db_stats.get("avg_matches_per_pair", 0),
        }
        stats.end_stage("Feature Matching", match_stats)
        
        # Quality check
        avg_matches = db_stats.get("avg_matches_per_pair", 0)
        if avg_matches < 50:
            print(f"\n  ⚠️  Warning: Low match count ({avg_matches:.0f}/pair)")
            print(f"      Consider: more overlap, sequential_overlap++, exhaustive matching")
        elif avg_matches > 200:
            print(f"\n  ✓ Good match count: {avg_matches:.0f}/pair")
    
    return success


def stage_sparse_reconstruction(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP sparse reconstruction (mapper).
    
    WHAT THIS DOES:
    Structure from Motion (SfM) - jointly estimates camera poses and 3D point
    positions from 2D feature correspondences. This is the core of COLMAP.
    
    ALGORITHM:
    1. Initialize: Pick two images with good matches, estimate relative pose
       from essential matrix, triangulate initial 3D points.
    2. Grow: Iteratively add images by:
       a. PnP (Perspective-n-Point): Estimate new camera pose from 2D-3D 
          correspondences between image features and existing 3D points
       b. Triangulate: Create new 3D points from features visible in 2+ images
       c. Bundle Adjustment: Jointly optimize all camera poses and 3D points
          to minimize total reprojection error
    3. Filter: Remove points with high reprojection error or small triangulation
       angles (poorly constrained depth).
    
    SPARSE POINTS (~10K-100K):
    - Only at detected SIFT feature locations
    - High confidence (multi-view verified)
    - Primarily for camera calibration, not surface reconstruction
    
    MULTIPLE MODELS:
    If the scene has disconnected components (e.g., insufficient overlap between
    some frames), COLMAP creates multiple models. We select the largest.
    
    OUTPUT: sparse/0/ (or sparse/1/, etc.) containing:
    - cameras.bin: intrinsic parameters (focal length, distortion)
    - images.bin: extrinsic parameters (rotation, translation per image)
    - points3D.bin: triangulated 3D points with colors and track info
    
    QUALITY METRICS:
    - Registration rate: % of images successfully localized (>90% is good)
    - Reprojection error: typically <1 pixel after bundle adjustment
    - Track length: avg number of images seeing each 3D point (>3 is good)
    """
    stats.start_stage("Sparse Reconstruction")
    
    database_path = workspace / "database.db"
    images_path = Path(config.images_dir)
    sparse_path = workspace / "sparse"
    sparse_path.mkdir(exist_ok=True)
    
    cmd = [
        "colmap", "mapper",
        "--database_path", str(database_path),
        "--image_path", str(images_path),
        "--output_path", str(sparse_path),
        "--Mapper.ba_global_max_num_iterations", str(config.mapper_ba_global_max_num_iterations),
        "--Mapper.ba_global_max_refinements", str(config.mapper_ba_global_max_refinements),
        "--Mapper.min_num_matches", str(config.mapper_min_num_matches),
        "--Mapper.init_min_num_inliers", str(config.mapper_init_min_num_inliers),
        "--Mapper.abs_pose_min_num_inliers", str(config.mapper_abs_pose_min_num_inliers),
        "--Mapper.filter_max_reproj_error", str(config.mapper_filter_max_reproj_error),
        "--Mapper.filter_min_tri_angle", str(config.mapper_filter_min_tri_angle),
    ]
    
    success, output = run_command(cmd, "Running sparse reconstruction", config.verbose, stream=config.verbose)
    
    if success:
        # Find the best model (one with most registered images)
        model_dirs = sorted([d for d in sparse_path.iterdir() if d.is_dir()])
        
        if model_dirs:
            # Find model with most images
            best_model = model_dirs[0]
            best_count = 0
            
            for model_dir in model_dirs:
                # Count images in this model by checking images.bin/txt
                images_bin = model_dir / "images.bin"
                images_txt = model_dir / "images.txt"
                
                if images_bin.exists():
                    # Binary format - estimate from file size (rough)
                    count = images_bin.stat().st_size // 200  # ~200 bytes per image entry
                elif images_txt.exists():
                    # Text format - count non-comment lines / 2 (2 lines per image)
                    with open(images_txt) as f:
                        lines = [l for l in f if l.strip() and not l.startswith('#')]
                        count = len(lines) // 2
                else:
                    count = 0
                
                if count > best_count:
                    best_count = count
                    best_model = model_dir
            
            if len(model_dirs) > 1:
                print(f"\n  📊 Found {len(model_dirs)} models, using '{best_model.name}' (~{best_count} images)")
            
            model_stats = get_sparse_model_stats(best_model)
            model_stats["num_models"] = len(model_dirs)
            model_stats["best_model"] = best_model.name
            
            # Store best model path for later stages
            config._best_sparse_model = str(best_model)
            
            stats.end_stage("Sparse Reconstruction", model_stats)
            
            # Quality check
            db_stats = get_database_stats(database_path)
            total_images = db_stats.get("num_images", 1)
            registered = model_stats.get("registered_images", 0)
            
            if isinstance(registered, int) and total_images > 0:
                pct = 100 * registered / total_images
                if pct < 50:
                    print(f"\n  ⚠️  Warning: Only {pct:.0f}% images registered ({registered}/{total_images})")
                    print(f"      Consider: more overlap, different matching, check image quality")
                elif pct > 80:
                    print(f"\n  ✓ Good registration: {pct:.0f}% ({registered}/{total_images})")
        else:
            print("\n  ✗ No models created!")
            stats.end_stage("Sparse Reconstruction", {"error": "No models created"})
            return False
    
    return success


def stage_undistortion(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP image undistortion.
    
    WHAT THIS DOES:
    Removes lens distortion from images using the camera model estimated during
    sparse reconstruction. Converts images to ideal pinhole camera geometry.
    
    WHY IT'S NEEDED:
    Real lenses have radial and tangential distortion - straight lines in the
    world appear curved in images, especially near edges. The dense stereo 
    algorithms assume pinhole geometry (straight lines stay straight), so we
    must undistort first.
    
    OPENCV DISTORTION MODEL (k1, k2, p1, p2):
    - k1, k2: radial distortion (barrel/pincushion effect)
    - p1, p2: tangential distortion (lens not parallel to sensor)
    
    Undistorted coordinates: 
        x' = x(1 + k1*r² + k2*r⁴) + 2*p1*x*y + p2*(r² + 2*x²)
        y' = y(1 + k1*r² + k2*r⁴) + p1*(r² + 2*y²) + 2*p2*x*y
    
    MASK HANDLING:
    Copies masks to dense/stereo/masks/ for use in fusion stage. Note that
    these masks are from distorted images - for best accuracy with significant
    distortion, masks should be regenerated from undistorted images.
    
    OUTPUT: dense/ containing:
    - images/: undistorted images
    - sparse/: copy of sparse model with updated camera (distortion zeroed)
    - stereo/: workspace for patch match (depth_maps/, normal_maps/)
    - stereo/masks/: copied masks for fusion filtering
    """
    stats.start_stage("Image Undistortion")
    
    # Use best model from sparse reconstruction, or default to 0
    if hasattr(config, '_best_sparse_model') and config._best_sparse_model:
        sparse_path = Path(config._best_sparse_model)
    else:
        sparse_path = workspace / "sparse" / "0"
    
    images_path = Path(config.images_dir)
    dense_path = workspace / "dense"
    dense_path.mkdir(exist_ok=True)
    
    cmd = [
        "colmap", "image_undistorter",
        "--image_path", str(images_path),
        "--input_path", str(sparse_path),
        "--output_path", str(dense_path),
        "--output_type", "COLMAP",
    ]
    
    success, output = run_command(cmd, "Undistorting images", config.verbose, stream=config.verbose)
    
    if success:
        undistorted_images = list((dense_path / "images").glob("*"))
        
        # Copy masks for stereo fusion if available
        # Note: These masks are from distorted images. For best results with 
        # significant lens distortion, masks should be regenerated from 
        # dense/images/ or undistorted using the camera model.
        masks_copied = 0
        if config.masks_dir and Path(config.masks_dir).exists():
            masks_root = Path(config.masks_dir)
            stereo_masks_dir = dense_path / "stereo" / "masks"
            
            # Preserve relative path structure (required by COLMAP)
            for img_path in images_path.rglob("*"):
                if img_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}:
                    # Get relative path from images root
                    rel_path = img_path.relative_to(images_path)
                    # Mask name: original filename + ".png"
                    mask_rel = rel_path.parent / (rel_path.name + ".png")
                    mask_src = masks_root / mask_rel
                    
                    if mask_src.exists():
                        mask_dst = stereo_masks_dir / mask_rel
                        mask_dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(mask_src, mask_dst)
                        masks_copied += 1
            
            if masks_copied > 0:
                print(f"  ✓ Copied {masks_copied} masks to {stereo_masks_dir}")
                print(f"  ⚠️  Note: Masks are from distorted images. For best accuracy with")
                print(f"      significant lens distortion, regenerate masks from dense/images/")
        
        stats.end_stage("Image Undistortion", {
            "undistorted_images": len(undistorted_images),
            "masks_copied": masks_copied
        })
    
    return success


def stage_patch_match_stereo(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP patch match stereo.
    
    WHAT THIS DOES:
    Multi-View Stereo (MVS) - estimates dense depth for EVERY pixel, not just
    feature points. Uses PatchMatch algorithm for efficient depth estimation.
    
    THIS IS THE SLOW PART: Hours for 600+ images with geometric consistency.
    
    ALGORITHM (per reference image):
    1. Initialize: Random depth and normal hypotheses per pixel
    2. Propagate: Copy depth/normal from neighboring pixels (good solutions
       spread spatially like a flood fill)
    3. Refine: Randomly perturb depth/normal, keep if photometric cost improves
    4. Repeat steps 2-3 for num_iterations
    
    PHOTOMETRIC COST:
    For each pixel's depth hypothesis, project the patch to neighboring views
    and compute NCC (Normalized Cross-Correlation). Low cost = consistent 
    appearance across views = correct depth.
    
    GEOMETRIC CONSISTENCY (geom_consistency=true):
    After initial depth estimation, check consistency between views:
    - Project pixel from image A to 3D using depth, then to image B
    - Check if image B's depth agrees with this projection
    - Filter inconsistent depths (reduces noise, fills holes)
    This roughly doubles computation time but significantly improves quality.
    
    NOTE: COLMAP's patch_match_stereo does NOT use masks. Depth is computed
    for all pixels. Masking happens later at fusion.
    
    OUTPUT: dense/stereo/ containing:
    - depth_maps/*.bin: per-pixel depth (float32, inverse depth)
    - normal_maps/*.bin: per-pixel surface normal (float32 x 3)
    
    PARAMETERS:
    - window_radius: patch size = (2*radius+1)². Larger = smoother but slower
    - num_samples: random samples per iteration. More = better but slower
    - num_iterations: PatchMatch iterations. 5 is usually sufficient
    """
    stats.start_stage("Patch Match Stereo")
    
    dense_path = workspace / "dense"
    
    cmd = [
        "colmap", "patch_match_stereo",
        "--workspace_path", str(dense_path),
        "--workspace_format", "COLMAP",
        "--PatchMatchStereo.window_radius", str(config.patch_match_window_radius),
        "--PatchMatchStereo.num_samples", str(config.patch_match_num_samples),
        "--PatchMatchStereo.num_iterations", str(config.patch_match_num_iterations),
        "--PatchMatchStereo.geom_consistency", "true" if config.patch_match_geom_consistency else "false",
        "--PatchMatchStereo.write_consistency_graph", "true" if config.patch_match_geom_consistency else "false",
        # For weakly textured surfaces (skin): lower threshold keeps more matches (FAQ)
        "--PatchMatchStereo.filter_min_ncc", str(config.patch_match_filter_min_ncc),
    ]
    
    # Add max_image_size if specified (for memory or speed control)
    if config.patch_match_max_image_size > 0:
        cmd.extend(["--PatchMatchStereo.max_image_size", str(config.patch_match_max_image_size)])
    
    success, output = run_command(cmd, "Computing dense depth maps", config.verbose, stream=config.verbose)
    
    if success:
        depth_maps = list((dense_path / "stereo" / "depth_maps").glob("*.bin"))
        stats.end_stage("Patch Match Stereo", {
            "depth_maps_generated": len(depth_maps)
        })
    
    return success


def stage_stereo_fusion(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP stereo fusion.
    
    WHAT THIS DOES:
    Merges per-image depth maps into a single consistent 3D point cloud.
    Each pixel with valid depth becomes a 3D point with color.
    
    WHY FUSION IS NEEDED:
    - Each image has its own depth map with noise and errors
    - Same 3D point is observed from multiple images at slightly different depths
    - Fusion averages/filters these into consistent geometry
    
    ALGORITHM:
    For each pixel in each depth map:
    1. Back-project to 3D using depth and camera pose
    2. Check consistency: project point to other views, compare depths
    3. If consistent across min_num_pixels views, add to point cloud
    4. Average position/color from all consistent observations
    
    MASK FILTERING (--StereoFusion.mask_path):
    When masks are provided, only points that project into white (nonzero)
    mask regions are kept. This filters the point cloud to the subject only,
    removing background geometry even though patch_match computed depth for
    everything.
    
    DENSE POINTS (~1M-50M):
    - One point per pixel with valid depth
    - Full surface coverage (not just features)
    - This is the geometry used for meshing
    
    OUTPUT: dense/fused.ply
    - PLY format point cloud
    - Each point: (x, y, z, nx, ny, nz, r, g, b)
    - Typically 5-20MB for a person, 50-200MB for a room
    
    PARAMETERS:
    - min_num_pixels: minimum views agreeing for a point to be kept (3 default)
    - max_reproj_error: max projection error in pixels (2.0 default)
    - max_depth_error: max relative depth difference (0.01 = 1% default)
    - max_normal_error: max normal angle difference in degrees (10° default)
    """
    stats.start_stage("Stereo Fusion")
    
    dense_path = workspace / "dense"
    fused_path = dense_path / "fused.ply"
    
    cmd = [
        "colmap", "stereo_fusion",
        "--workspace_path", str(dense_path),
        "--workspace_format", "COLMAP",
        "--input_type", "geometric" if config.patch_match_geom_consistency else "photometric",
        "--output_path", str(fused_path),
        "--StereoFusion.min_num_pixels", str(config.fusion_min_num_pixels),
        "--StereoFusion.max_reproj_error", str(config.fusion_max_reproj_error),
        "--StereoFusion.max_depth_error", str(config.fusion_max_depth_error),
        "--StereoFusion.max_normal_error", str(config.fusion_max_normal_error),
    ]
    
    # Add mask path for point cloud filtering (use copied masks in stereo dir)
    stereo_masks_dir = dense_path / "stereo" / "masks"
    if stereo_masks_dir.exists() and any(stereo_masks_dir.rglob("*.png")):
        cmd.extend(["--StereoFusion.mask_path", str(stereo_masks_dir)])
        print(f"  Using masks for fusion filtering: {stereo_masks_dir}")
    
    success, output = run_command(cmd, "Fusing depth maps", config.verbose, stream=config.verbose)
    
    if success:
        dense_stats = get_dense_stats(workspace)
        stats.end_stage("Stereo Fusion", {
            "fused_ply_mb": dense_stats.get("fused_ply_size_mb", 0),
            "fused_points": dense_stats.get("fused_points_estimate", 0),
        })
    
    return success


def stage_pointcloud_cleaning(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Clean the fused point cloud by removing outliers.
    
    WHAT THIS DOES:
    Removes noise and outliers from the fused point cloud using statistical
    filtering, bounding box cropping, and/or cluster-based methods.
    
    WHY CLEANING IS NEEDED:
    - Stereo fusion can produce outlier points from:
      - Depth errors at occlusion boundaries
      - Moving objects during capture (hands, clothing)
      - Background/floor reflections
      - Multi-view inconsistencies
    - These outliers cause artifacts in Poisson meshing
    - Statistical filtering removes points far from the main surface
    
    METHODS:
    - statistical: Remove points with few/distant neighbors (default)
      Uses k-NN to find outliers based on local point density
    - bbox: Remove points outside a bounding box (percentile-based)
      Crops extreme outliers that are clearly wrong
    - cluster: Keep only largest connected component (DBSCAN)
      Good for isolated subject with disconnected noise
    
    NORMALS:
    Poisson meshing requires surface normals. COLMAP's fused.ply includes
    normals from the depth maps. If cleaning corrupts normals (shouldn't
    happen with our implementation), we can re-estimate them.
    
    OUTPUT: dense/fused_clean.ply
    - Cleaned point cloud with normals preserved
    - Input for Poisson meshing
    
    PARAMETERS:
    - cleaning_method: "statistical", "bbox", "cluster", or comma-separated
    - cleaning_neighbors: k for k-NN in statistical method (30)
    - cleaning_std: std deviation threshold for statistical method (0.75)
    """
    stats.start_stage("Point Cloud Cleaning")
    
    dense_path = workspace / "dense"
    fused_path = dense_path / "fused.ply"
    cleaned_path = dense_path / "fused_clean.ply"
    
    if not fused_path.exists():
        print(f"  ✗ Fused point cloud not found: {fused_path}")
        return False
    
    try:
        import open3d as o3d
        import numpy as np
    except ImportError:
        print("  ✗ Open3D required for point cloud cleaning")
        print("    Install with: pip install open3d")
        return False
    
    # Load point cloud
    print(f"  Loading {fused_path}...")
    pcd = o3d.io.read_point_cloud(str(fused_path))
    original_count = len(pcd.points)
    
    has_colors = pcd.has_colors()
    has_normals = pcd.has_normals()
    print(f"  Loaded {original_count:,} points (colors: {has_colors}, normals: {has_normals})")
    
    # Parse cleaning methods
    methods = [m.strip() for m in config.cleaning_method.split(',')]
    
    for method in methods:
        print(f"\n  Applying {method} outlier removal...")
        before_count = len(pcd.points)
        
        if method == "statistical":
            # Statistical outlier removal
            pcd, inlier_indices = pcd.remove_statistical_outlier(
                nb_neighbors=config.cleaning_neighbors,
                std_ratio=config.cleaning_std
            )
            
        elif method == "bbox":
            # Bounding box filtering using percentiles
            points = np.asarray(pcd.points)
            percentile = 2.5  # Keep middle 95%
            
            bounds = []
            for i in range(3):
                pmin, pmax = np.percentile(points[:, i], [percentile, 100 - percentile])
                margin = (pmax - pmin) * 0.05
                bounds.extend([pmin - margin, pmax + margin])
            
            mask = (
                (points[:, 0] >= bounds[0]) & (points[:, 0] <= bounds[1]) &
                (points[:, 1] >= bounds[2]) & (points[:, 1] <= bounds[3]) &
                (points[:, 2] >= bounds[4]) & (points[:, 2] <= bounds[5])
            )
            
            pcd = pcd.select_by_index(np.where(mask)[0])
            print(f"    Bounds: X[{bounds[0]:.2f}, {bounds[1]:.2f}] "
                  f"Y[{bounds[2]:.2f}, {bounds[3]:.2f}] Z[{bounds[4]:.2f}, {bounds[5]:.2f}]")
            
        elif method == "cluster":
            # DBSCAN clustering - keep largest cluster
            try:
                labels = np.array(pcd.cluster_dbscan(eps=0.05, min_points=10))
                if len(labels) > 0 and labels.max() >= 0:
                    # Find largest cluster
                    unique, counts = np.unique(labels[labels >= 0], return_counts=True)
                    largest = unique[np.argmax(counts)]
                    pcd = pcd.select_by_index(np.where(labels == largest)[0])
                    print(f"    Kept largest cluster ({counts.max():,} points)")
            except Exception as e:
                print(f"    Warning: DBSCAN failed: {e}")
        
        else:
            print(f"    Warning: Unknown method '{method}', skipping")
            continue
        
        removed = before_count - len(pcd.points)
        print(f"    Removed {removed:,} points ({100*removed/before_count:.1f}%)")
    
    # Estimate normals if missing and requested
    if config.cleaning_estimate_normals and not pcd.has_normals():
        print(f"\n  Estimating normals...")
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(k=15)
        print(f"    Estimated normals for {len(pcd.points):,} points")
    
    # Save cleaned point cloud
    print(f"\n  Saving to {cleaned_path}...")
    o3d.io.write_point_cloud(str(cleaned_path), pcd)
    
    final_count = len(pcd.points)
    size_mb = cleaned_path.stat().st_size / (1024 * 1024)
    
    stats.end_stage("Point Cloud Cleaning", {
        "original_points": original_count,
        "cleaned_points": final_count,
        "removed_points": original_count - final_count,
        "removal_percent": round(100 * (original_count - final_count) / original_count, 1),
        "has_normals": pcd.has_normals(),
        "cleaned_ply_mb": round(size_mb, 1),
    })
    
    return True


def stage_poisson_meshing(config: ColmapConfig, workspace: Path, stats: StatsTracker) -> bool:
    """Run COLMAP Poisson surface reconstruction.
    
    WHAT THIS DOES:
    Converts the fused point cloud into a watertight triangle mesh using
    Screened Poisson Surface Reconstruction.
    
    WHY MESHING:
    - Point clouds have gaps between points
    - Meshes provide continuous surfaces for rendering, physics, texturing
    - Watertight meshes required for many downstream applications
    
    ALGORITHM:
    1. Estimate surface normals at each point (from depth map normals)
    2. Construct implicit function whose gradient matches normal field
       (solve Poisson equation: ∇²f = ∇·N)
    3. Extract isosurface (where f = constant) using Marching Cubes
    4. Trim low-confidence regions based on point density
    
    DEPTH PARAMETER (9-13):
    Controls octree depth = mesh resolution:
    - depth=9: ~500K faces, coarse, fast
    - depth=11: ~2M faces, good balance (default)
    - depth=13: ~8M+ faces, very detailed, slow, large files
    
    Each +1 depth roughly quadruples face count.
    
    TRIM PARAMETER:
    Removes mesh faces in regions with low point density (likely noise or
    extrapolation artifacts). Higher trim = more aggressive removal.
    - trim=7.0: moderate trimming (default)
    - trim=10.0: aggressive (cleaner but may remove detail)
    
    LIMITATIONS:
    - Assumes watertight surface (fills holes, may close open surfaces)
    - Smooths sharp features
    - No texture mapping (just vertex colors from point cloud)
    
    For textured meshes, consider external tools like:
    - MVS-Texturing
    - Meshroom's texturing
    - Manual UV mapping in Blender
    
    OUTPUT: dense/meshed-poisson.ply
    - Triangle mesh with vertex colors
    - Typically 10-100MB depending on depth setting
    """
    stats.start_stage("Poisson Meshing")
    
    dense_path = workspace / "dense"
    
    # Use cleaned point cloud if available, otherwise fall back to raw fused
    cleaned_path = dense_path / "fused_clean.ply"
    raw_fused_path = dense_path / "fused.ply"
    
    if cleaned_path.exists():
        fused_path = cleaned_path
        print(f"  Using cleaned point cloud: {cleaned_path.name}")
    elif raw_fused_path.exists():
        fused_path = raw_fused_path
        print(f"  Using raw fused point cloud: {raw_fused_path.name}")
    else:
        print(f"  ✗ No fused point cloud found in {dense_path}")
        return False
    
    meshed_path = dense_path / "meshed-poisson.ply"
    
    cmd = [
        "colmap", "poisson_mesher",
        "--input_path", str(fused_path),
        "--output_path", str(meshed_path),
        "--PoissonMeshing.depth", str(config.poisson_depth),
        "--PoissonMeshing.trim", str(config.poisson_trim),
    ]
    
    success, output = run_command(cmd, f"Creating mesh (depth={config.poisson_depth})", config.verbose, stream=config.verbose)
    
    if success:
        dense_stats = get_dense_stats(workspace)
        stats.end_stage("Poisson Meshing", {
            "input_ply": fused_path.name,
            "mesh_mb": dense_stats.get("mesh_ply_size_mb", 0),
            "mesh_vertices": dense_stats.get("mesh_vertices", 0),
            "mesh_faces": dense_stats.get("mesh_faces", 0),
        })
    
    return success


# ============================================================================
# Main Pipeline
# ============================================================================

def run_pipeline(config: ColmapConfig) -> bool:
    """Run the full COLMAP reconstruction pipeline."""
    
    # Validate paths
    workspace = Path(config.workspace)
    images_path = Path(config.images_dir)
    
    if not images_path.exists():
        print(f"Error: Images directory not found: {images_path}")
        return False
    
    # Count images
    image_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    images = [f for f in images_path.iterdir() if f.suffix.lower() in image_exts]
    print(f"\n📷 Found {len(images)} images in {images_path}")
    
    if len(images) < 3:
        print("Error: Need at least 3 images for reconstruction")
        return False
    
    # Create workspace
    workspace.mkdir(parents=True, exist_ok=True)
    
    # Initialize stats tracker
    stats = StatsTracker(workspace)
    stats.stats["config"] = asdict(config)
    stats.stats["num_input_images"] = len(images)
    
    print(f"\n🏗️  COLMAP Reconstruction Pipeline")
    print(f"   Workspace: {workspace}")
    print(f"   Images:    {images_path} ({len(images)} images)")
    print(f"   Quality:   {config.quality_preset}")
    if config.masks_dir:
        print(f"   Masks:     {config.masks_dir}")
    
    # Apply quality preset
    config.apply_quality_preset()
    
    # Run stages
    stages = [
        ("feature_extraction", stage_feature_extraction),
        ("feature_matching", stage_feature_matching),
        ("sparse_reconstruction", stage_sparse_reconstruction),
    ]
    
    if config.run_dense:
        stages.extend([
            ("undistortion", stage_undistortion),
            ("patch_match_stereo", stage_patch_match_stereo),
            ("stereo_fusion", stage_stereo_fusion),
        ])
        
        # Add cleaning stage if enabled (between fusion and meshing)
        if config.run_cleaning:
            stages.append(("pointcloud_cleaning", stage_pointcloud_cleaning))
    
    if config.run_meshing:
        stages.append(("poisson_meshing", stage_poisson_meshing))
    
    for stage_name, stage_func in stages:
        success = stage_func(config, workspace, stats)
        if not success:
            print(f"\n❌ Pipeline failed at stage: {stage_name}")
            stats.save()
            return False
    
    # Save final stats
    stats.save()
    
    # Print summary
    print_summary(workspace, stats)
    
    return True


def print_summary(workspace: Path, stats: StatsTracker):
    """Print final summary of reconstruction."""
    
    print(f"\n{'='*60}")
    print(f"  ✅ RECONSTRUCTION COMPLETE")
    print(f"{'='*60}")
    
    print(f"\n📁 Output files:")
    
    sparse_model = workspace / "sparse" / "0"
    if sparse_model.exists():
        print(f"   Sparse model:  {sparse_model}/")
    
    dense_path = workspace / "dense"
    if (dense_path / "fused.ply").exists():
        print(f"   Dense points:  {dense_path / 'fused.ply'}")
    
    if (dense_path / "fused_clean.ply").exists():
        print(f"   Cleaned pts:   {dense_path / 'fused_clean.ply'}")
    
    if (dense_path / "meshed-poisson.ply").exists():
        print(f"   Mesh:          {dense_path / 'meshed-poisson.ply'}")
    
    print(f"   Stats:         {workspace / 'reconstruction_stats.json'}")
    
    # Key metrics
    stages = stats.stats.get("stages", {})
    
    print(f"\n📊 Key metrics:")
    
    if "Feature Extraction" in stages:
        fe = stages["Feature Extraction"]
        print(f"   Features/image: {fe.get('avg_keypoints_per_image', 'N/A')}")
    
    if "Feature Matching" in stages:
        fm = stages["Feature Matching"]
        print(f"   Verified pairs: {fm.get('verified_pairs', 'N/A')}")
        print(f"   Matches/pair:   {fm.get('avg_matches_per_pair', 'N/A')}")
    
    if "Sparse Reconstruction" in stages:
        sr = stages["Sparse Reconstruction"]
        print(f"   Registered:     {sr.get('registered_images', 'N/A')}")
        print(f"   3D points:      {sr.get('num_3d_points', 'N/A')}")
    
    if "Point Cloud Cleaning" in stages:
        pc = stages["Point Cloud Cleaning"]
        print(f"   Cleaned points: {pc.get('cleaned_points', 'N/A'):,} ({pc.get('removal_percent', 0)}% removed)")
    
    if "Poisson Meshing" in stages:
        pm = stages["Poisson Meshing"]
        print(f"   Mesh vertices:  {pm.get('mesh_vertices', 'N/A')}")
        print(f"   Mesh faces:     {pm.get('mesh_faces', 'N/A')}")
    
    print(f"\n⏱️  Total time: {stats.stats.get('total_time', 'N/A')}")


# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run full COLMAP reconstruction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Generate default config
    python run_colmap_reconstruction.py --generate-config config.yaml
    
    # Run with config file
    python run_colmap_reconstruction.py --config config.yaml
    
    # Run with CLI parameters
    python run_colmap_reconstruction.py --workspace data/project --images data/project
    
    # Override config with CLI
    python run_colmap_reconstruction.py --config config.yaml --quality extreme --max_features 16384
"""
    )
    
    # Config file
    parser.add_argument("--config", "-c", help="Config file (YAML or JSON)")
    parser.add_argument("--generate-config", metavar="PATH", help="Generate default config file and exit")
    
    # Path overrides
    parser.add_argument("--workspace", "-w", help="Workspace directory")
    parser.add_argument("--images", "-i", help="Images directory")
    parser.add_argument("--masks", "-m", help="Masks directory (for background removal)")
    parser.add_argument("--camera-init", help="Camera initialization file (cameras.txt)")
    parser.add_argument("--image-list", help="File listing images to process (one per line)")
    
    # Quality preset
    parser.add_argument("--quality", choices=["low", "medium", "high", "extreme"],
                        help="Quality preset")
    
    # Feature extraction overrides
    parser.add_argument("--max-features", type=int, help="Max SIFT features per image")
    parser.add_argument("--camera-model", choices=["SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"],
                        help="Camera model")
    
    # Matching overrides
    parser.add_argument("--matching", choices=["sequential", "exhaustive", "vocab_tree"],
                        help="Matching type")
    parser.add_argument("--overlap", type=int, help="Sequential matching overlap")
    
    # Reconstruction overrides
    parser.add_argument("--no-dense", action="store_true", help="Skip dense reconstruction")
    parser.add_argument("--no-mesh", action="store_true", help="Skip meshing")
    parser.add_argument("--poisson-depth", type=int, help="Poisson mesh depth (9-13)")
    
    # Cleaning overrides
    parser.add_argument("--no-clean", action="store_true", help="Skip point cloud cleaning")
    parser.add_argument("--cleaning-method", type=str, 
                        help="Cleaning method: statistical, bbox, cluster, or comma-separated")
    parser.add_argument("--cleaning-std", type=float,
                        help="Std deviation threshold for statistical cleaning (default: 0.75)")
    parser.add_argument("--cleaning-neighbors", type=int,
                        help="K neighbors for statistical cleaning (default: 30)")
    
    # Output
    parser.add_argument("--quiet", "-q", action="store_true", help="Less verbose output")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Generate config and exit
    if args.generate_config:
        save_default_config(Path(args.generate_config))
        return
    
    # Check COLMAP
    if not check_colmap_available():
        print("Error: COLMAP not found in PATH")
        print("Install: https://colmap.github.io/install.html")
        sys.exit(1)
    
    # Load config
    if args.config:
        config = load_config(Path(args.config))
    else:
        config = ColmapConfig()
    
    # Apply CLI overrides
    if args.workspace:
        config.workspace = args.workspace
    if args.images:
        config.images_dir = args.images
    if args.masks:
        config.masks_dir = args.masks
    if args.camera_init:
        config.camera_init = args.camera_init
    if args.image_list:
        config.image_list = args.image_list
    if args.quality:
        config.quality_preset = args.quality
    if args.max_features:
        config.max_features = args.max_features
    if args.camera_model:
        config.camera_model = args.camera_model
    if args.matching:
        config.matching_type = args.matching
    if args.overlap:
        config.sequential_overlap = args.overlap
    if args.no_dense:
        config.run_dense = False
    if args.no_mesh:
        config.run_meshing = False
    if args.poisson_depth:
        config.poisson_depth = args.poisson_depth
    if args.no_clean:
        config.run_cleaning = False
    if args.cleaning_method:
        config.cleaning_method = args.cleaning_method
    if args.cleaning_std:
        config.cleaning_std = args.cleaning_std
    if args.cleaning_neighbors:
        config.cleaning_neighbors = args.cleaning_neighbors
    if args.quiet:
        config.verbose = False
    
    # Validate required paths
    if not config.workspace:
        print("Error: --workspace required")
        sys.exit(1)
    if not config.images_dir:
        # Default to workspace
        config.images_dir = config.workspace
    
    # Resolve all paths to absolute
    config.workspace = str(Path(config.workspace).resolve())
    config.images_dir = str(Path(config.images_dir).resolve())
    if config.masks_dir:
        config.masks_dir = str(Path(config.masks_dir).resolve())
    if config.camera_init:
        config.camera_init = str(Path(config.camera_init).resolve())
    if config.image_list:
        config.image_list = str(Path(config.image_list).resolve())
    
    # Run pipeline
    success = run_pipeline(config)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()