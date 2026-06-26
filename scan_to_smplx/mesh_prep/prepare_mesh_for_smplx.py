#!/usr/bin/env python3
"""
Unified Mesh Preprocessing Pipeline for SMPL-X Fitting

Orchestrates all preprocessing steps to prepare a COLMAP mesh for SMPL-X fitting:
1. Cleaning: Remove noise, extract largest component, Poisson reconstruction
2. Simplification: Reduce to target vertex count while preserving shape
3. Scaling: Scale to real-world height and center at origin

Usage:
    # Full pipeline with defaults
    python prepare_mesh_for_smplx.py -i mesh.ply -o ./prepared/

    # Custom settings
    python prepare_mesh_for_smplx.py -i mesh.ply -o ./prepared/ \\
        --target-vertices 50000 \\
        --target-height 1.75 \\
        --poisson-depth 10

    # Skip steps (if mesh is already clean/simplified)
    python prepare_mesh_for_smplx.py -i mesh.ply -o ./prepared/ \\
        --skip-cleaning --skip-simplification

As module:
    from scan_to_smplx.mesh_prep import prepare_mesh_for_smplx
    
    final_path, stats = prepare_mesh_for_smplx(
        input_path="mesh.ply",
        output_dir="./prepared/",
        target_vertices=50000,
        target_height=1.7,
    )
"""

import argparse
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import numpy as np

try:
    import open3d as o3d
except ImportError:
    raise ImportError("Open3D required: pip install open3d")

# Try to import from smpl_retargeting if available
try:
    from .config import PipelineConfig, MeshCleaningConfig
    from .base import MeshProcessor
    from .mesh_cleaning import MeshCleaner
    from .mesh_simplification import MeshSimplifier
    from .mesh_scaling import MeshScaler
    SMPL_RETARGETING_AVAILABLE = True
except ImportError:
    SMPL_RETARGETING_AVAILABLE = False


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class CleaningParams:
    """Parameters for mesh cleaning stage."""
    # Poisson reconstruction
    poisson_depth: int = 9
    num_samples: int = 300000
    density_quantile: float = 0.001
    
    # Outlier removal
    remove_outliers: bool = True
    outlier_neighbors: int = 20
    outlier_std_ratio: float = 2.0
    
    # Component extraction
    keep_largest_cluster: bool = True
    
    # Watertightness
    enforce_watertight: bool = False


@dataclass
class SimplificationParams:
    """Parameters for mesh simplification stage."""
    target_vertices: int = 50000
    preserve_colors: bool = True


@dataclass
class ScalingParams:
    """Parameters for mesh scaling stage."""
    target_height: float = 1.7  # meters
    up_axis: str = 'y'
    center_mesh: bool = True


@dataclass
class PreprocessingParams:
    """Complete preprocessing parameters."""
    cleaning: CleaningParams = field(default_factory=CleaningParams)
    simplification: SimplificationParams = field(default_factory=SimplificationParams)
    scaling: ScalingParams = field(default_factory=ScalingParams)
    
    # Pipeline control
    skip_cleaning: bool = False
    skip_simplification: bool = False
    skip_scaling: bool = False
    
    # Output control
    save_intermediates: bool = True
    verbose: bool = True


# =============================================================================
# Standalone Implementation (when smpl_retargeting not available)
# =============================================================================

def load_mesh(path: Path) -> o3d.geometry.TriangleMesh:
    """Load mesh from file."""
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.vertices) == 0:
        raise ValueError(f"Empty mesh: {path}")
    return mesh


def save_mesh(mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
    """Save mesh to file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), mesh)


def get_mesh_stats(mesh: o3d.geometry.TriangleMesh) -> Dict[str, Any]:
    """Get mesh statistics."""
    vertices = np.asarray(mesh.vertices)
    bounds_min = vertices.min(axis=0)
    bounds_max = vertices.max(axis=0)
    dims = bounds_max - bounds_min
    
    return {
        'vertices': len(mesh.vertices),
        'faces': len(mesh.triangles),
        'has_colors': mesh.has_vertex_colors(),
        'has_normals': mesh.has_vertex_normals(),
        'is_watertight': mesh.is_watertight(),
        'bounds_min': bounds_min.tolist(),
        'bounds_max': bounds_max.tolist(),
        'dimensions': dims.tolist(),
        'height_y': float(dims[1]),
        'height_z': float(dims[2]),
    }


def log(msg: str, verbose: bool = True):
    """Print log message."""
    if verbose:
        print(f"  {msg}")


# =============================================================================
# Cleaning Stage
# =============================================================================

def clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    params: CleaningParams,
    verbose: bool = True
) -> Tuple[o3d.geometry.TriangleMesh, Dict[str, Any]]:
    """
    Clean mesh using Poisson reconstruction pipeline.
    
    Steps:
    1. Remove degenerate geometry
    2. Extract largest connected component
    3. Sample point cloud from surface
    4. Remove statistical outliers
    5. Reconstruct watertight surface via Poisson
    """
    stats = {'input': get_mesh_stats(mesh)}
    
    # Step 1: Remove degenerate geometry
    log("Removing degenerate geometry...", verbose)
    initial_verts = len(mesh.vertices)
    initial_tris = len(mesh.triangles)
    
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_non_manifold_edges()
    
    stats['degenerate_verts_removed'] = initial_verts - len(mesh.vertices)
    stats['degenerate_tris_removed'] = initial_tris - len(mesh.triangles)
    log(f"  Removed {stats['degenerate_verts_removed']} vertices, "
        f"{stats['degenerate_tris_removed']} triangles", verbose)
    
    # Step 2: Extract largest connected component
    if params.keep_largest_cluster:
        log("Extracting largest connected component...", verbose)
        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        
        if len(cluster_n_triangles) > 0:
            largest_idx = cluster_n_triangles.argmax()
            triangles_to_remove = triangle_clusters != largest_idx
            mesh.remove_triangles_by_mask(triangles_to_remove)
            mesh.remove_unreferenced_vertices()
            stats['num_clusters'] = len(cluster_n_triangles)
            stats['largest_cluster_tris'] = int(cluster_n_triangles[largest_idx])
            log(f"  Kept largest of {stats['num_clusters']} components "
                f"({stats['largest_cluster_tris']} triangles)", verbose)
    
    # Step 3: Sample point cloud
    log(f"Sampling {params.num_samples:,} points from surface...", verbose)
    pcd = mesh.sample_points_poisson_disk(
        number_of_points=params.num_samples,
        init_factor=5
    )
    stats['sampled_points'] = len(pcd.points)
    log(f"  Sampled {stats['sampled_points']:,} points", verbose)
    
    # Step 4: Remove outliers
    if params.remove_outliers:
        log("Removing statistical outliers...", verbose)
        initial_pts = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=params.outlier_neighbors,
            std_ratio=params.outlier_std_ratio
        )
        stats['outliers_removed'] = initial_pts - len(pcd.points)
        log(f"  Removed {stats['outliers_removed']:,} outlier points", verbose)
    
    # Step 5: Poisson reconstruction
    log(f"Running Poisson reconstruction (depth={params.poisson_depth})...", verbose)
    
    # Estimate normals
    if not pcd.has_normals():
        pcd.estimate_normals()
        pcd.orient_normals_consistent_tangent_plane(30)
    
    mesh_clean, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=params.poisson_depth
    )
    
    stats['poisson_initial_verts'] = len(mesh_clean.vertices)
    stats['poisson_initial_watertight'] = mesh_clean.is_watertight()
    log(f"  Initial: {stats['poisson_initial_verts']:,} vertices, "
        f"watertight: {stats['poisson_initial_watertight']}", verbose)
    
    # Density filtering
    if params.density_quantile > 0:
        densities = np.asarray(densities)
        threshold = np.quantile(densities, params.density_quantile)
        vertices_to_remove = densities < threshold
        num_removed = vertices_to_remove.sum()
        
        mesh_clean.remove_vertices_by_mask(vertices_to_remove)
        stats['density_filtered_verts'] = int(num_removed)
        log(f"  Removed {num_removed:,} low-density vertices", verbose)
    
    # Watertight enforcement
    if params.enforce_watertight and not mesh_clean.is_watertight():
        log("Attempting watertight enforcement...", verbose)
        mesh_clean.remove_degenerate_triangles()
        mesh_clean.remove_duplicated_vertices()
        mesh_clean.remove_duplicated_triangles()
        mesh_clean.remove_unreferenced_vertices()
        mesh_clean.remove_non_manifold_edges()
    
    mesh_clean.compute_vertex_normals()
    
    stats['output'] = get_mesh_stats(mesh_clean)
    
    watertight = mesh_clean.is_watertight()
    log(f"  Final: {len(mesh_clean.vertices):,} vertices, "
        f"{len(mesh_clean.triangles):,} faces, watertight: {watertight}", verbose)
    
    if not watertight:
        log("  ⚠️  WARNING: Mesh is NOT watertight!", verbose)
    else:
        log("  ✓ Mesh is watertight", verbose)
    
    return mesh_clean, stats


# =============================================================================
# Simplification Stage
# =============================================================================

def simplify_mesh(
    mesh: o3d.geometry.TriangleMesh,
    params: SimplificationParams,
    verbose: bool = True
) -> Tuple[o3d.geometry.TriangleMesh, Dict[str, Any]]:
    """
    Simplify mesh using quadric decimation.
    """
    stats = {'input': get_mesh_stats(mesh)}
    initial_verts = len(mesh.vertices)
    
    if initial_verts <= params.target_vertices:
        log(f"Mesh already has {initial_verts:,} vertices "
            f"(target: {params.target_vertices:,}), skipping", verbose)
        stats['skipped'] = True
        stats['output'] = stats['input']
        return mesh, stats
    
    log(f"Simplifying {initial_verts:,} → {params.target_vertices:,} vertices...", verbose)
    
    # Preserve colors if present
    has_colors = mesh.has_vertex_colors()
    if has_colors and params.preserve_colors:
        colors = np.asarray(mesh.vertex_colors).copy()
        source_verts = np.asarray(mesh.vertices).copy()
    
    # Quadric decimation (target triangles ≈ 2× vertices)
    target_tris = params.target_vertices * 2
    mesh_simple = mesh.simplify_quadric_decimation(
        target_number_of_triangles=target_tris
    )
    
    # If still too many vertices, use vertex clustering
    if len(mesh_simple.vertices) > params.target_vertices * 1.2:
        log("  Applying additional vertex clustering...", verbose)
        vertices = np.asarray(mesh.vertices)
        bbox = vertices.max(axis=0) - vertices.min(axis=0)
        volume = np.prod(bbox)
        voxel_size = (volume / params.target_vertices) ** (1/3)
        mesh_simple = mesh.simplify_vertex_clustering(voxel_size=voxel_size)
    
    # Transfer colors
    if has_colors and params.preserve_colors:
        log("  Transferring vertex colors...", verbose)
        from scipy.spatial import cKDTree
        tree = cKDTree(source_verts)
        target_verts = np.asarray(mesh_simple.vertices)
        _, indices = tree.query(target_verts, k=1)
        mesh_simple.vertex_colors = o3d.utility.Vector3dVector(colors[indices])
    
    # Clean up
    mesh_simple.remove_degenerate_triangles()
    mesh_simple.remove_unreferenced_vertices()
    mesh_simple.compute_vertex_normals()
    
    final_verts = len(mesh_simple.vertices)
    reduction = 100 * (1 - final_verts / initial_verts)
    
    stats['output'] = get_mesh_stats(mesh_simple)
    stats['reduction_percent'] = reduction
    
    log(f"  Result: {final_verts:,} vertices ({reduction:.1f}% reduction)", verbose)
    
    return mesh_simple, stats


# =============================================================================
# Scaling Stage
# =============================================================================

def scale_mesh(
    mesh: o3d.geometry.TriangleMesh,
    params: ScalingParams,
    verbose: bool = True
) -> Tuple[o3d.geometry.TriangleMesh, Dict[str, Any]]:
    """
    Scale mesh to target height and center at origin.
    """
    stats = {'input': get_mesh_stats(mesh)}
    
    vertices = np.asarray(mesh.vertices).copy()
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[params.up_axis.lower()]
    
    # Current height
    current_height = vertices[:, axis_idx].max() - vertices[:, axis_idx].min()
    stats['input_height'] = current_height
    
    if current_height < 1e-6:
        raise ValueError(f"Mesh height is near zero along {params.up_axis}-axis")
    
    # Scale factor
    scale_factor = params.target_height / current_height
    stats['scale_factor'] = scale_factor
    
    log(f"Scaling: {current_height:.4f} → {params.target_height:.4f} "
        f"(factor: {scale_factor:.4f})", verbose)
    
    # Apply scale
    vertices *= scale_factor
    
    # Center mesh
    if params.center_mesh:
        # Center X and Z, put feet at Y=0
        centroid_x = (vertices[:, 0].max() + vertices[:, 0].min()) / 2
        centroid_z = (vertices[:, 2].max() + vertices[:, 2].min()) / 2
        min_y = vertices[:, 1].min()
        
        vertices[:, 0] -= centroid_x
        vertices[:, 1] -= min_y
        vertices[:, 2] -= centroid_z
        
        log(f"  Centered at origin (feet at Y=0)", verbose)
    
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.compute_vertex_normals()
    
    # Verify
    final_height = np.asarray(mesh.vertices)[:, axis_idx].ptp()
    stats['output_height'] = final_height
    stats['output'] = get_mesh_stats(mesh)
    
    log(f"  Final height: {final_height:.4f}m", verbose)
    
    return mesh, stats


# =============================================================================
# Main Pipeline
# =============================================================================

def prepare_mesh_for_smplx(
    input_path: Path,
    output_dir: Path,
    params: Optional[PreprocessingParams] = None,
    **kwargs
) -> Tuple[Path, Dict[str, Any]]:
    """
    Complete preprocessing pipeline for SMPL-X fitting.
    
    Args:
        input_path: Path to input mesh (.ply)
        output_dir: Output directory
        params: Preprocessing parameters
        **kwargs: Override specific parameters:
            - target_vertices: int
            - target_height: float
            - poisson_depth: int
            - skip_cleaning: bool
            - skip_simplification: bool
            - skip_scaling: bool
            - verbose: bool
    
    Returns:
        Tuple of (final_mesh_path, statistics_dict)
    """
    if params is None:
        params = PreprocessingParams()
    
    # Apply kwargs
    if 'target_vertices' in kwargs:
        params.simplification.target_vertices = kwargs['target_vertices']
    if 'target_height' in kwargs:
        params.scaling.target_height = kwargs['target_height']
    if 'poisson_depth' in kwargs:
        params.cleaning.poisson_depth = kwargs['poisson_depth']
    if 'skip_cleaning' in kwargs:
        params.skip_cleaning = kwargs['skip_cleaning']
    if 'skip_simplification' in kwargs:
        params.skip_simplification = kwargs['skip_simplification']
    if 'skip_scaling' in kwargs:
        params.skip_scaling = kwargs['skip_scaling']
    if 'verbose' in kwargs:
        params.verbose = kwargs['verbose']
    
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    verbose = params.verbose
    
    all_stats = {
        'input_path': str(input_path),
        'output_dir': str(output_dir),
        'params': {
            'target_vertices': params.simplification.target_vertices,
            'target_height': params.scaling.target_height,
            'poisson_depth': params.cleaning.poisson_depth,
        },
        'stages': {},
    }
    
    if verbose:
        print("=" * 70)
        print("SMPL-X MESH PREPROCESSING PIPELINE")
        print("=" * 70)
        print(f"\nInput:  {input_path}")
        print(f"Output: {output_dir}/")
        print(f"\nStages:")
        if not params.skip_cleaning:
            print(f"  1. Clean (Poisson depth={params.cleaning.poisson_depth})")
        if not params.skip_simplification:
            print(f"  2. Simplify → {params.simplification.target_vertices:,} vertices")
        if not params.skip_scaling:
            print(f"  3. Scale → {params.scaling.target_height}m height")
        print()
    
    start_time = time.time()
    
    # Load input mesh
    if verbose:
        print("-" * 70)
        print("Loading input mesh...")
    mesh = load_mesh(input_path)
    all_stats['input'] = get_mesh_stats(mesh)
    if verbose:
        print(f"  {all_stats['input']['vertices']:,} vertices, "
              f"{all_stats['input']['faces']:,} faces")
    
    current_mesh = mesh
    
    # Stage 1: Cleaning
    if not params.skip_cleaning:
        if verbose:
            print("\n" + "-" * 70)
            print("STAGE 1: CLEANING")
            print("-" * 70)
        
        current_mesh, clean_stats = clean_mesh(current_mesh, params.cleaning, verbose)
        all_stats['stages']['cleaning'] = clean_stats
        
        if params.save_intermediates:
            clean_path = output_dir / f"{input_path.stem}-cleaned.ply"
            save_mesh(current_mesh, clean_path)
            if verbose:
                print(f"  Saved: {clean_path}")
    else:
        if verbose:
            print("\n⏭️  Skipping cleaning stage")
    
    # Stage 2: Simplification
    if not params.skip_simplification:
        if verbose:
            print("\n" + "-" * 70)
            print("STAGE 2: SIMPLIFICATION")
            print("-" * 70)
        
        current_mesh, simp_stats = simplify_mesh(current_mesh, params.simplification, verbose)
        all_stats['stages']['simplification'] = simp_stats
        
        if params.save_intermediates:
            k = params.simplification.target_vertices // 1000
            simp_path = output_dir / f"{input_path.stem}-simplified-{k}k.ply"
            save_mesh(current_mesh, simp_path)
            if verbose:
                print(f"  Saved: {simp_path}")
    else:
        if verbose:
            print("\n⏭️  Skipping simplification stage")
    
    # Stage 3: Scaling
    if not params.skip_scaling:
        if verbose:
            print("\n" + "-" * 70)
            print("STAGE 3: SCALING")
            print("-" * 70)
        
        current_mesh, scale_stats = scale_mesh(current_mesh, params.scaling, verbose)
        all_stats['stages']['scaling'] = scale_stats
    else:
        if verbose:
            print("\n⏭️  Skipping scaling stage")
    
    # Save final mesh
    final_path = output_dir / f"{input_path.stem}-final.ply"
    save_mesh(current_mesh, final_path)
    
    all_stats['total_time'] = time.time() - start_time
    all_stats['final_mesh'] = str(final_path)
    all_stats['output'] = get_mesh_stats(current_mesh)
    
    # Save stats
    stats_path = output_dir / "preprocessing_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(all_stats, f, indent=2, default=str)
    
    if verbose:
        print("\n" + "=" * 70)
        print("✅ PREPROCESSING COMPLETE")
        print("=" * 70)
        print(f"\n📁 Output files:")
        print(f"   Final mesh: {final_path}")
        print(f"   Statistics: {stats_path}")
        print(f"\n📊 Final mesh:")
        print(f"   Vertices:   {all_stats['output']['vertices']:,}")
        print(f"   Faces:      {all_stats['output']['faces']:,}")
        print(f"   Watertight: {'✓' if all_stats['output']['is_watertight'] else '✗'}")
        print(f"   Height:     {all_stats['output']['height_y']:.3f}m")
        print(f"\n⏱️  Total time: {all_stats['total_time']:.1f}s")
        print(f"\n🚀 Next step - Fit SMPL-X:")
        print(f"   python fit_smplx.py --mesh {final_path}")
        print("=" * 70)
    
    return final_path, all_stats


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Prepare mesh for SMPL-X fitting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with defaults
  %(prog)s -i mesh.ply -o ./prepared/

  # Custom target settings
  %(prog)s -i mesh.ply -o ./prepared/ \\
      --target-vertices 100000 \\
      --target-height 1.8

  # High quality cleaning
  %(prog)s -i mesh.ply -o ./prepared/ \\
      --poisson-depth 11 \\
      --num-samples 500000

  # Skip cleaning (if mesh already clean)
  %(prog)s -i mesh.ply -o ./prepared/ --skip-cleaning

  # Troubleshoot watertightness
  %(prog)s -i mesh.ply -o ./prepared/ \\
      --density-quantile 0.0 \\
      --enforce-watertight
        """
    )
    
    # Input/Output
    parser.add_argument('-i', '--input', type=Path, required=True,
                        help="Input mesh path (.ply)")
    parser.add_argument('-o', '--output', type=Path, default=Path('./prepared'),
                        help="Output directory (default: ./prepared)")
    
    # Cleaning parameters
    clean_group = parser.add_argument_group('Cleaning')
    clean_group.add_argument('--poisson-depth', type=int, default=9,
                             help="Poisson reconstruction depth (default: 9)")
    clean_group.add_argument('--num-samples', type=int, default=300000,
                             help="Points to sample for Poisson (default: 300000)")
    clean_group.add_argument('--density-quantile', type=float, default=0.001,
                             help="Density quantile filter (0=disabled, default: 0.001)")
    clean_group.add_argument('--outlier-neighbors', type=int, default=20,
                             help="Neighbors for outlier detection (default: 20)")
    clean_group.add_argument('--outlier-std', type=float, default=2.0,
                             help="Std ratio for outliers (default: 2.0)")
    clean_group.add_argument('--no-outlier-removal', action='store_true',
                             help="Skip outlier removal")
    clean_group.add_argument('--no-largest-cluster', action='store_true',
                             help="Don't extract largest component")
    clean_group.add_argument('--enforce-watertight', action='store_true',
                             help="Try to enforce watertightness")
    
    # Simplification parameters
    simp_group = parser.add_argument_group('Simplification')
    simp_group.add_argument('--target-vertices', type=int, default=50000,
                            help="Target vertex count (default: 50000)")
    simp_group.add_argument('--no-color-transfer', action='store_true',
                            help="Don't transfer colors during simplification")
    
    # Scaling parameters
    scale_group = parser.add_argument_group('Scaling')
    scale_group.add_argument('--target-height', type=float, default=1.7,
                             help="Target height in meters (default: 1.7)")
    scale_group.add_argument('--up-axis', choices=['x', 'y', 'z'], default='y',
                             help="Up axis (default: y)")
    scale_group.add_argument('--no-center', action='store_true',
                             help="Don't center mesh at origin")
    
    # Pipeline control
    pipeline_group = parser.add_argument_group('Pipeline')
    pipeline_group.add_argument('--skip-cleaning', action='store_true',
                                help="Skip cleaning stage")
    pipeline_group.add_argument('--skip-simplification', action='store_true',
                                help="Skip simplification stage")
    pipeline_group.add_argument('--skip-scaling', action='store_true',
                                help="Skip scaling stage")
    pipeline_group.add_argument('--no-intermediates', action='store_true',
                                help="Don't save intermediate files")
    parser.add_argument('-q', '--quiet', action='store_true',
                        help="Suppress output")
    
    args = parser.parse_args()
    
    # Validate
    if not args.input.exists():
        print(f"❌ Error: Input not found: {args.input}")
        return 1
    
    # Build params
    params = PreprocessingParams(
        cleaning=CleaningParams(
            poisson_depth=args.poisson_depth,
            num_samples=args.num_samples,
            density_quantile=args.density_quantile,
            remove_outliers=not args.no_outlier_removal,
            outlier_neighbors=args.outlier_neighbors,
            outlier_std_ratio=args.outlier_std,
            keep_largest_cluster=not args.no_largest_cluster,
            enforce_watertight=args.enforce_watertight,
        ),
        simplification=SimplificationParams(
            target_vertices=args.target_vertices,
            preserve_colors=not args.no_color_transfer,
        ),
        scaling=ScalingParams(
            target_height=args.target_height,
            up_axis=args.up_axis,
            center_mesh=not args.no_center,
        ),
        skip_cleaning=args.skip_cleaning,
        skip_simplification=args.skip_simplification,
        skip_scaling=args.skip_scaling,
        save_intermediates=not args.no_intermediates,
        verbose=not args.quiet,
    )
    
    try:
        final_path, stats = prepare_mesh_for_smplx(args.input, args.output, params)
        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())