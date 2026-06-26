"""
Camera transformation utilities.

Provides functions for transforming points between world and camera coordinates,
computing camera centers, and creating camera matrices from look-at parameters.

These utilities work with camera extrinsics (R, t) and complement the
CameraProjector class in camera_projection.py which handles full projection
including intrinsics.
"""

import numpy as np
from typing import Tuple


def world_to_camera(
    points_world: np.ndarray,
    R: np.ndarray,
    t: np.ndarray
) -> np.ndarray:
    """
    Transform points from world to camera coordinates.

    Args:
        points_world: (N, 3) array of 3D points in world coordinates
                      or (3,) single point
        R: 3x3 rotation matrix (world to camera)
        t: 3x1 translation vector (world to camera)

    Returns:
        points_cam: (N, 3) array of 3D points in camera coordinates
    """
    if points_world.ndim == 1:
        return R @ points_world + t
    else:
        return (R @ points_world.T).T + t


def camera_to_world(
    points_cam: np.ndarray,
    R: np.ndarray,
    t: np.ndarray
) -> np.ndarray:
    """
    Transform points from camera to world coordinates.

    Args:
        points_cam: (N, 3) array of 3D points in camera coordinates
                    or (3,) single point
        R: 3x3 rotation matrix (world to camera)
        t: 3x1 translation vector (world to camera)

    Returns:
        points_world: (N, 3) array of 3D points in world coordinates
    """
    if points_cam.ndim == 1:
        return R.T @ (points_cam - t)
    else:
        return (R.T @ (points_cam - t).T).T


def get_camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """
    Compute camera center in world coordinates.

    The camera center C satisfies: R @ C + t = 0

    Args:
        R: 3x3 rotation matrix (world to camera)
        t: 3x1 translation vector (world to camera)

    Returns:
        C: 3x1 camera center in world coordinates
    """
    return -R.T @ t


def look_at_matrix(
    eye: np.ndarray,
    center: np.ndarray,
    up: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create camera extrinsics from look-at parameters.

    Constructs a camera positioned at 'eye', looking towards 'center',
    with the given 'up' vector defining the camera's vertical orientation.

    Args:
        eye: Camera position in world coordinates (3,)
        center: Look-at target in world coordinates (3,)
        up: Up vector (3,) - typically [0, 1, 0] or [0, -1, 0]

    Returns:
        R: 3x3 rotation matrix (world to camera)
        t: 3x1 translation vector (world to camera)
    """
    # Build camera coordinate frame
    z = center - eye  # Forward direction (camera Z-axis)
    z = z / np.linalg.norm(z)

    x = np.cross(up, z)  # Right direction (camera X-axis)
    x = x / np.linalg.norm(x)

    y = np.cross(z, x)  # Up direction (camera Y-axis)

    # Rotation matrix (camera axes in world coordinates)
    # Each row is a camera axis expressed in world coordinates
    R_world_to_cam = np.vstack([x, y, z])

    # Extrinsics: world to camera transformation
    R = R_world_to_cam
    t = -R @ eye

    return R, t