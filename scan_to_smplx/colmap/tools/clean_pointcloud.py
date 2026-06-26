#!/usr/bin/env python3
"""
Point Cloud Cleaning Script

Removes outliers from COLMAP dense reconstruction output using multiple methods:
1. Statistical outlier removal (based on neighbor distances)
2. Cluster-based filtering (keeps largest connected component)
3. Bounding box cropping (manual or auto-detected)

Usage:
    python clean_pointcloud.py input.ply -o output.ply
    python clean_pointcloud.py input.ply -o output.ply --method statistical --neighbors 50 --std 2.0
    python clean_pointcloud.py input.ply -o output.ply --method cluster --min-cluster 1000
    python clean_pointcloud.py input.ply -o output.ply --method bbox --bounds -2 2 -2 2 -2 2
    python clean_pointcloud.py input.ply -o output.ply --method all  # Apply all methods sequentially
"""

import argparse
import numpy as np
from pathlib import Path
import sys
import time


def load_ply(filepath):
    """
    Load PLY file, returns points (N,3), colors (N,3) or (N,4), and normals (N,3).
    Preserves normals for Poisson meshing compatibility.
    """
    import open3d as o3d
    
    pcd = o3d.io.read_point_cloud(str(filepath))
    points = np.asarray(pcd.points)
    
    colors = None
    if pcd.has_colors():
        colors = np.asarray(pcd.colors)
        
    normals = None
    if pcd.has_normals():
        normals = np.asarray(pcd.normals)
        
    return points, colors, normals


def save_ply(filepath, points, colors=None, normals=None):
    """
    Save points, colors, and normals to PLY file.
    Preserves normals for Poisson meshing compatibility.
    """
    import open3d as o3d
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    if colors is not None:
        # Ensure colors are float 0-1 for Open3D
        colors = np.asarray(colors)
        if colors.max() > 1.0:
            colors = colors / 255.0
        if colors.shape[1] == 4:
            colors = colors[:, :3]
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(normals)
        
    o3d.io.write_point_cloud(str(filepath), pcd)


def statistical_outlier_removal(points, colors=None, normals=None, nb_neighbors=50, std_ratio=2.0):
    """
    Remove points that are farther than std_ratio * std from their neighbors.
    
    Args:
        points: (N, 3) array of points
        colors: (N, 3) or (N, 4) array of colors, optional
        normals: (N, 3) array of normals, optional
        nb_neighbors: Number of neighbors to analyze for each point
        std_ratio: Standard deviation multiplier threshold
        
    Returns:
        Filtered points, colors, normals, and boolean mask
    """
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        # Statistical outlier removal
        _, inlier_indices = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio
        )
        
        mask = np.zeros(len(points), dtype=bool)
        mask[inlier_indices] = True
        
    except ImportError:
        print("Open3D not available, using scipy KDTree (slower)...")
        from scipy.spatial import cKDTree
        
        tree = cKDTree(points)
        distances, _ = tree.query(points, k=nb_neighbors + 1)
        
        # Mean distance to k nearest neighbors (excluding self)
        mean_distances = distances[:, 1:].mean(axis=1)
        
        # Filter based on global statistics
        global_mean = mean_distances.mean()
        global_std = mean_distances.std()
        threshold = global_mean + std_ratio * global_std
        
        mask = mean_distances < threshold
    
    filtered_points = points[mask]
    filtered_colors = colors[mask] if colors is not None else None
    filtered_normals = normals[mask] if normals is not None else None
    
    return filtered_points, filtered_colors, filtered_normals, mask


def cluster_outlier_removal(points, colors=None, normals=None, eps=0.05, min_samples=10, keep_largest=True, min_cluster_size=1000):
    """
    Remove outliers using DBSCAN clustering - keeps largest cluster(s).
    
    Args:
        points: (N, 3) array of points
        colors: (N, 3) or (N, 4) array of colors, optional
        normals: (N, 3) array of normals, optional
        eps: DBSCAN epsilon (max distance between points in cluster)
        min_samples: Minimum points to form a cluster
        keep_largest: If True, keep only the largest cluster
        min_cluster_size: Minimum size for a cluster to be kept
        
    Returns:
        Filtered points, colors, normals, and boolean mask
    """
    try:
        from sklearn.cluster import DBSCAN
    except ImportError:
        print("ERROR: scikit-learn required for cluster-based filtering")
        print("Install with: pip install scikit-learn")
        return points, colors, normals, np.ones(len(points), dtype=bool)
    
    print(f"  Running DBSCAN (eps={eps}, min_samples={min_samples})...")
    
    # Normalize points for better DBSCAN performance
    centroid = points.mean(axis=0)
    scale = np.abs(points - centroid).max()
    normalized = (points - centroid) / scale
    
    # Adjust eps for normalized scale
    normalized_eps = eps / scale if scale > 0 else eps
    
    clustering = DBSCAN(eps=normalized_eps, min_samples=min_samples, n_jobs=-1).fit(normalized)
    labels = clustering.labels_
    
    # Count cluster sizes (ignore noise label -1)
    unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
    
    if len(unique_labels) == 0:
        print("  WARNING: No clusters found, returning all points")
        return points, colors, normals, np.ones(len(points), dtype=bool)
    
    print(f"  Found {len(unique_labels)} clusters, sizes: {sorted(counts, reverse=True)[:5]}...")
    
    if keep_largest:
        # Keep only the largest cluster
        largest_label = unique_labels[np.argmax(counts)]
        mask = labels == largest_label
        print(f"  Keeping largest cluster (label={largest_label}, size={counts.max():,})")
    else:
        # Keep all clusters above minimum size
        valid_labels = unique_labels[counts >= min_cluster_size]
        mask = np.isin(labels, valid_labels)
        print(f"  Keeping {len(valid_labels)} clusters with size >= {min_cluster_size}")
    
    filtered_points = points[mask]
    filtered_colors = colors[mask] if colors is not None else None
    filtered_normals = normals[mask] if normals is not None else None
    
    return filtered_points, filtered_colors, filtered_normals, mask


def bbox_outlier_removal(points, colors=None, normals=None, bounds=None, auto_percentile=2.5):
    """
    Remove outliers outside a bounding box.
    
    Args:
        points: (N, 3) array of points
        colors: (N, 3) or (N, 4) array of colors, optional
        normals: (N, 3) array of normals, optional
        bounds: [xmin, xmax, ymin, ymax, zmin, zmax] or None for auto
        auto_percentile: If bounds is None, use this percentile for auto bounds
        
    Returns:
        Filtered points, colors, normals, and boolean mask
    """
    if bounds is None:
        # Auto-detect bounds using percentiles (robust to outliers)
        percentiles = [auto_percentile, 100 - auto_percentile]
        bounds = []
        for i in range(3):
            pmin, pmax = np.percentile(points[:, i], percentiles)
            # Add small margin
            margin = (pmax - pmin) * 0.05
            bounds.extend([pmin - margin, pmax + margin])
        print(f"  Auto bounds (p={auto_percentile}%): X[{bounds[0]:.2f}, {bounds[1]:.2f}] "
              f"Y[{bounds[2]:.2f}, {bounds[3]:.2f}] Z[{bounds[4]:.2f}, {bounds[5]:.2f}]")
    
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    
    mask = (
        (points[:, 0] >= xmin) & (points[:, 0] <= xmax) &
        (points[:, 1] >= ymin) & (points[:, 1] <= ymax) &
        (points[:, 2] >= zmin) & (points[:, 2] <= zmax)
    )
    
    filtered_points = points[mask]
    filtered_colors = colors[mask] if colors is not None else None
    filtered_normals = normals[mask] if normals is not None else None
    
    return filtered_points, filtered_colors, filtered_normals, mask


def radius_outlier_removal(points, colors=None, normals=None, nb_points=16, radius=0.05):
    """
    Remove points with fewer than nb_points neighbors within radius.
    
    Args:
        points: (N, 3) array of points
        colors: optional colors array
        normals: (N, 3) array of normals, optional
        nb_points: Minimum neighbors required within radius
        radius: Search radius
        
    Returns:
        Filtered points, colors, normals, and boolean mask
    """
    try:
        import open3d as o3d
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        _, inlier_indices = pcd.remove_radius_outlier(
            nb_points=nb_points,
            radius=radius
        )
        
        mask = np.zeros(len(points), dtype=bool)
        mask[inlier_indices] = True
        
    except ImportError:
        print("Open3D not available, using scipy KDTree...")
        from scipy.spatial import cKDTree
        
        tree = cKDTree(points)
        neighbor_counts = tree.query_ball_point(points, r=radius, return_length=True)
        
        # Subtract 1 because query includes the point itself
        mask = (neighbor_counts - 1) >= nb_points
    
    filtered_points = points[mask]
    filtered_colors = colors[mask] if colors is not None else None
    filtered_normals = normals[mask] if normals is not None else None
    
    return filtered_points, filtered_colors, filtered_normals, mask


def center_pointcloud(points):
    """Center point cloud at origin"""
    centroid = points.mean(axis=0)
    return points - centroid, centroid


def estimate_scale(points):
    """Estimate human-like scale factor (assumes person ~1.7m tall)"""
    height = points[:, 1].max() - points[:, 1].min()
    return 1.7 / height if height > 0 else 1.0


def main():
    parser = argparse.ArgumentParser(
        description='Clean point cloud by removing outliers',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Statistical outlier removal (default, good general-purpose)
  python clean_pointcloud.py fused.ply -o clean.ply --method statistical

  # Keep only largest cluster (good for isolated subject)  
  python clean_pointcloud.py fused.ply -o clean.ply --method cluster

  # Auto bounding box (removes extreme outliers)
  python clean_pointcloud.py fused.ply -o clean.ply --method bbox --percentile 1

  # Manual bounding box
  python clean_pointcloud.py fused.ply -o clean.ply --method bbox --bounds -1 1 -0.5 2 -1 1

  # All methods combined (most aggressive)
  python clean_pointcloud.py fused.ply -o clean.ply --method all

  # Chain multiple methods
  python clean_pointcloud.py fused.ply -o clean.ply --method bbox,statistical,cluster
        """
    )
    
    parser.add_argument('input', type=Path, help='Input PLY file')
    parser.add_argument('-o', '--output', type=Path, required=True, help='Output PLY file')
    
    parser.add_argument('--method', type=str, default='statistical',
                        help='Cleaning method: statistical, cluster, bbox, radius, all, or comma-separated list')
    
    # Statistical parameters
    parser.add_argument('--neighbors', type=int, default=50,
                        help='Number of neighbors for statistical method (default: 50)')
    parser.add_argument('--std', type=float, default=2.0,
                        help='Std deviation ratio for statistical method (default: 2.0)')
    
    # Cluster parameters  
    parser.add_argument('--eps', type=float, default=0.05,
                        help='DBSCAN epsilon for cluster method (default: 0.05)')
    parser.add_argument('--min-samples', type=int, default=10,
                        help='DBSCAN min samples (default: 10)')
    parser.add_argument('--min-cluster', type=int, default=1000,
                        help='Minimum cluster size to keep (default: 1000)')
    parser.add_argument('--keep-largest-only', action='store_true',
                        help='Keep only the single largest cluster')
    
    # Bbox parameters
    parser.add_argument('--bounds', type=float, nargs=6, metavar=('XMIN', 'XMAX', 'YMIN', 'YMAX', 'ZMIN', 'ZMAX'),
                        help='Manual bounding box')
    parser.add_argument('--percentile', type=float, default=2.5,
                        help='Percentile for auto bbox (default: 2.5)')
    
    # Radius parameters
    parser.add_argument('--radius', type=float, default=0.05,
                        help='Search radius for radius method (default: 0.05)')
    parser.add_argument('--min-neighbors', type=int, default=16,
                        help='Min neighbors within radius (default: 16)')
    
    # General options
    parser.add_argument('--center', action='store_true',
                        help='Center point cloud at origin after cleaning')
    parser.add_argument('--scale-human', action='store_true',
                        help='Scale to approximate human height (~1.7m)')
    parser.add_argument('--estimate-normals', action='store_true',
                        help='Estimate normals if missing (required for Poisson meshing)')
    parser.add_argument('--normal-radius', type=float, default=0.05,
                        help='Radius for normal estimation (default: 0.05)')
    parser.add_argument('--normal-nn', type=int, default=30,
                        help='Max neighbors for normal estimation (default: 30)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output')
    
    args = parser.parse_args()
    
    # Validate input
    if not args.input.exists():
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)
    
    # Load point cloud
    print(f"Loading {args.input}...")
    t0 = time.time()
    points, colors, normals = load_ply(args.input)
    print(f"  Loaded {len(points):,} points in {time.time()-t0:.1f}s")
    print(f"  Has colors: {colors is not None}")
    print(f"  Has normals: {normals is not None}")
    print(f"  Bounds: X[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
          f"Y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
          f"Z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")
    
    original_count = len(points)
    
    # Parse methods
    if args.method == 'all':
        methods = ['bbox', 'statistical', 'cluster']
    else:
        methods = [m.strip() for m in args.method.split(',')]
    
    # Apply cleaning methods
    for method in methods:
        print(f"\nApplying {method} outlier removal...")
        t0 = time.time()
        
        if method == 'statistical':
            points, colors, normals, mask = statistical_outlier_removal(
                points, colors, normals,
                nb_neighbors=args.neighbors,
                std_ratio=args.std
            )
            
        elif method == 'cluster':
            points, colors, normals, mask = cluster_outlier_removal(
                points, colors, normals,
                eps=args.eps,
                min_samples=args.min_samples,
                keep_largest=args.keep_largest_only or True,
                min_cluster_size=args.min_cluster
            )
            
        elif method == 'bbox':
            points, colors, normals, mask = bbox_outlier_removal(
                points, colors, normals,
                bounds=args.bounds,
                auto_percentile=args.percentile
            )
            
        elif method == 'radius':
            points, colors, normals, mask = radius_outlier_removal(
                points, colors, normals,
                nb_points=args.min_neighbors,
                radius=args.radius
            )
            
        else:
            print(f"  WARNING: Unknown method '{method}', skipping")
            continue
        
        removed = (~mask).sum() if isinstance(mask, np.ndarray) else 0
        print(f"  Removed {removed:,} points ({100*removed/len(mask):.1f}%) in {time.time()-t0:.1f}s")
        print(f"  Remaining: {len(points):,} points")
    
    # Post-processing
    if args.center:
        print("\nCentering point cloud...")
        points, centroid = center_pointcloud(points)
        print(f"  Shifted by {centroid}")
    
    if args.scale_human:
        print("\nScaling to human size...")
        scale = estimate_scale(points)
        points = points * scale
        print(f"  Scale factor: {scale:.4f}")
    
    # Estimate normals if missing and requested
    if args.estimate_normals and normals is None:
        print("\nEstimating normals...")
        import open3d as o3d
        t0 = time.time()
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if colors is not None:
            colors_float = colors / 255.0 if colors.max() > 1.0 else colors
            if colors_float.shape[1] == 4:
                colors_float = colors_float[:, :3]
            pcd.colors = o3d.utility.Vector3dVector(colors_float)
        
        # Estimate normals
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=args.normal_radius, 
                max_nn=args.normal_nn
            )
        )
        
        # Orient normals consistently (tries to point outward)
        pcd.orient_normals_consistent_tangent_plane(k=15)
        
        normals = np.asarray(pcd.normals)
        print(f"  Estimated {len(normals):,} normals in {time.time()-t0:.1f}s")
    
    # Final stats
    print(f"\n{'='*50}")
    print(f"Final: {len(points):,} / {original_count:,} points ({100*len(points)/original_count:.1f}%)")
    print(f"Has colors: {colors is not None}")
    print(f"Has normals: {normals is not None}")
    print(f"Bounds: X[{points[:,0].min():.2f}, {points[:,0].max():.2f}] "
          f"Y[{points[:,1].min():.2f}, {points[:,1].max():.2f}] "
          f"Z[{points[:,2].min():.2f}, {points[:,2].max():.2f}]")
    
    # Save
    print(f"\nSaving to {args.output}...")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_ply(args.output, points, colors, normals)
    
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"  Saved {size_mb:.1f} MB")
    print("Done!")


if __name__ == '__main__':
    main()