"""
Coordinate system conversions between COLMAP, OpenGL, and SMPL.

This module provides pure coordinate transformations between different
coordinate system conventions used in computer vision and graphics.

Coordinate System Conventions:
- COLMAP/OpenCV: X-right, Y-down, Z-forward
- OpenGL: X-right, Y-up, Z-backward
- SMPL/SMPLX: X-right, Y-up, Z-forward (standard computer graphics)
"""

import numpy as np
from typing import Tuple


def colmap_to_opengl(R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert COLMAP camera to OpenGL convention.

    COLMAP: X-right, Y-down, Z-forward
    OpenGL: X-right, Y-up, Z-backward

    Args:
        R: 3x3 rotation matrix (world to camera, COLMAP convention)
        t: 3x1 translation vector (world to camera, COLMAP convention)

    Returns:
        R_gl: 3x3 rotation matrix (OpenGL convention)
        t_gl: 3x1 translation vector (OpenGL convention)
    """
    # Flip Y and Z axes
    flip_yz = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1]
    ])

    R_gl = flip_yz @ R
    t_gl = flip_yz @ t

    return R_gl, t_gl


def opengl_to_colmap(R_gl: np.ndarray, t_gl: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert OpenGL camera to COLMAP convention.

    OpenGL: X-right, Y-up, Z-backward
    COLMAP: X-right, Y-down, Z-forward

    Args:
        R_gl: 3x3 rotation matrix (OpenGL convention)
        t_gl: 3x1 translation vector (OpenGL convention)

    Returns:
        R: 3x3 rotation matrix (COLMAP convention)
        t: 3x1 translation vector (COLMAP convention)
    """
    # Flip Y and Z axes (same transformation as colmap_to_opengl)
    flip_yz = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, -1]
    ])

    R = flip_yz @ R_gl
    t = flip_yz @ t_gl

    return R, t


def colmap_to_smpl_coords(points: np.ndarray) -> np.ndarray:
    """
    Convert 3D points from COLMAP to SMPL/SMPLX coordinate system.

    COLMAP: X-right, Y-down, Z-forward
    SMPL: X-right, Y-up, Z-forward

    Args:
        points: (N, 3) array of 3D points in COLMAP coordinates
                or (3,) single point

    Returns:
        points_smpl: (N, 3) array of 3D points in SMPL coordinates
    """
    # Flip Y axis (down → up)
    transform = np.array([
        [1, 0, 0],
        [0, -1, 0],
        [0, 0, 1]
    ])

    if points.ndim == 1:
        return transform @ points
    else:
        return (transform @ points.T).T


def smpl_to_colmap_coords(points: np.ndarray) -> np.ndarray:
    """
    Convert 3D points from SMPL/SMPLX to COLMAP coordinate system.

    SMPL: X-right, Y-up, Z-forward
    COLMAP: X-right, Y-down, Z-forward

    Args:
        points: (N, 3) array of 3D points in SMPL coordinates
                or (3,) single point

    Returns:
        points_colmap: (N, 3) array of 3D points in COLMAP coordinates
    """
    # Flip Y axis (up → down)
    # Same transformation as colmap_to_smpl_coords (involution)
    return colmap_to_smpl_coords(points)