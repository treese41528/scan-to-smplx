"""
Mesh alignment and registration utilities.

Provides functions for aligning COLMAP reconstructions to SMPL/SMPLX body models
using Procrustes analysis and rigid transformations with scale.

Primary use case: Aligning COLMAP mesh reconstructions to SMPLX parametric body models
for accurate color transfer during motion sequences.
"""

import numpy as np
from typing import Tuple


def align_reconstruction_to_smpl(
    reconstruction_points: np.ndarray,
    smpl_points: np.ndarray,
    method: str = "procrustes"
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Compute rigid transformation to align reconstruction to SMPL/SMPLX coordinate system.

    This is the primary entry point for COLMAP → SMPLX alignment.

    Args:
        reconstruction_points: (N, 3) points from COLMAP reconstruction
        smpl_points: (N, 3) corresponding SMPL/SMPLX points
        method: Alignment method ("procrustes" currently supported)

    Returns:
        R: 3x3 rotation matrix
        t: 3x1 translation vector
        scale: Uniform scale factor

    Example:
        >>> colmap_vertices = load_colmap_mesh()
        >>> smplx_vertices = smplx_model.vertices[correspondence_indices]
        >>> R, t, scale = align_reconstruction_to_smpl(colmap_vertices, smplx_vertices)
        >>> aligned_colmap = apply_transform(colmap_vertices, R, t, scale)
    """
    if method == "procrustes":
        return procrustes_alignment(reconstruction_points, smpl_points)
    else:
        raise ValueError(f"Unknown alignment method: {method}")


def procrustes_alignment(
    source: np.ndarray,
    target: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Procrustes alignment with rotation, translation, and uniform scale.

    Finds optimal R, t, s such that: target ≈ s * R @ source + t
    Minimizes: ||target - (s * R @ source + t)||²

    This is a closed-form solution using SVD for rotation estimation.

    Args:
        source: (N, 3) source points (e.g., COLMAP mesh vertices)
        target: (N, 3) target points (e.g., SMPLX mesh vertices)

    Returns:
        R: 3x3 rotation matrix (det(R) = +1)
        t: 3x1 translation vector
        scale: Uniform scale factor (positive)

    Reference:
        Umeyama, "Least-squares estimation of transformation parameters
        between two point patterns", IEEE PAMI 1991
    """
    # Center the point clouds
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    source_centered = source - source_mean
    target_centered = target - target_mean

    # Compute scale based on variances
    source_scale = np.sqrt((source_centered ** 2).sum())
    target_scale = np.sqrt((target_centered ** 2).sum())
    scale = target_scale / source_scale

    # Normalize for rotation estimation
    source_normalized = source_centered / source_scale
    target_normalized = target_centered / target_scale

    # Compute optimal rotation using SVD
    H = source_normalized.T @ target_normalized
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure proper rotation (det(R) = +1, not reflection)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Compute translation
    t = target_mean - scale * (R @ source_mean)

    return R, t, scale


def apply_transform(
    points: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    scale: float = 1.0
) -> np.ndarray:
    """
    Apply rigid transformation with uniform scale to points.

    Transforms points according to: points_out = scale * (R @ points) + t

    Args:
        points: (N, 3) input points or (3,) single point
        R: 3x3 rotation matrix
        t: 3x1 translation vector
        scale: Uniform scale factor (default: 1.0)

    Returns:
        transformed_points: (N, 3) transformed points

    Example:
        >>> # After alignment, transform entire COLMAP mesh
        >>> R, t, scale = align_reconstruction_to_smpl(colmap_pts, smplx_pts)
        >>> colmap_mesh_aligned = apply_transform(colmap_mesh_vertices, R, t, scale)
    """
    if points.ndim == 1:
        return scale * (R @ points) + t
    else:
        return scale * (R @ points.T).T + t


def compute_alignment_error(
    source: np.ndarray,
    target: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    scale: float
) -> float:
    """
    Compute RMS alignment error after transformation.

    Useful for validating alignment quality.

    Args:
        source: (N, 3) source points
        target: (N, 3) target points
        R: 3x3 rotation matrix from alignment
        t: 3x1 translation vector from alignment
        scale: Scale factor from alignment

    Returns:
        rmse: Root mean square error in the same units as input points
    """
    source_transformed = apply_transform(source, R, t, scale)
    squared_errors = ((source_transformed - target) ** 2).sum(axis=1)
    rmse = np.sqrt(squared_errors.mean())
    return rmse