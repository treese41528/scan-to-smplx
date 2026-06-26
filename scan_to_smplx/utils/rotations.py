"""
Rotation utilities for SMPL models.

Provides functions for converting between rotation representations and
properly composing rotations.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from typing import Any, Union

# torch is optional: these utilities operate on numpy arrays, and only convert
# torch tensors to numpy when one happens to be passed in. Importing torch lazily
# lets the core install (without the optional [smplx] extra) use this module.
try:
    import torch
    _TorchTensor = torch.Tensor
except ImportError:  # pragma: no cover - torch is an optional dependency
    torch = None

    class _TorchTensor:  # sentinel so isinstance(...) is always safe/False
        pass


def axis_angle_to_rotation_matrix(axis_angle: Union[np.ndarray, _TorchTensor]) -> np.ndarray:
    """
    Convert axis-angle representation to rotation matrix.
    
    Args:
        axis_angle: Axis-angle rotation (3,) or (N, 3)
        
    Returns:
        Rotation matrix (3, 3) or (N, 3, 3)
    """
    # Convert torch tensor to numpy if needed
    if isinstance(axis_angle, _TorchTensor):
        axis_angle = axis_angle.detach().cpu().numpy()
    
    # Handle single rotation or batch
    if axis_angle.ndim == 1:
        axis_angle = axis_angle.reshape(1, 3)
        return_single = True
    else:
        return_single = False
    
    # Convert using scipy
    rot = R.from_rotvec(axis_angle)
    mat = rot.as_matrix()
    
    if return_single:
        return mat[0]
    return mat


def rotation_matrix_to_axis_angle(rotation_matrix: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to axis-angle representation.
    
    Args:
        rotation_matrix: Rotation matrix (3, 3) or (N, 3, 3)
        
    Returns:
        Axis-angle rotation (3,) or (N, 3)
    """
    if rotation_matrix.ndim == 2:
        rotation_matrix = rotation_matrix.reshape(1, 3, 3)
        return_single = True
    else:
        return_single = False
    
    rot = R.from_matrix(rotation_matrix)
    axis_angle = rot.as_rotvec()
    
    if return_single:
        return axis_angle[0]
    return axis_angle


def compose_rotations(rot1_aa: Union[np.ndarray, _TorchTensor], 
                     rot2_aa: Union[np.ndarray, _TorchTensor]) -> np.ndarray:
    """
    Compose two rotations given in axis-angle format.
    
    Computes: R_composed = R1 @ R2 (apply R2 first, then R1)
    
    This is the mathematically correct way to compose rotations.
    DO NOT simply add axis-angle vectors!
    
    Args:
        rot1_aa: First rotation in axis-angle (3,)
        rot2_aa: Second rotation in axis-angle (3,)
        
    Returns:
        Composed rotation in axis-angle (3,)
        
    Example:
        >>> # Apply a relative rotation on top of a base orientation
        >>> composed = compose_rotations(base_orient, delta_orient)
    """
    # Convert to rotation matrices
    R1 = axis_angle_to_rotation_matrix(rot1_aa)
    R2 = axis_angle_to_rotation_matrix(rot2_aa)
    
    # Compose via matrix multiplication
    R_composed = R1 @ R2
    
    # Convert back to axis-angle
    return rotation_matrix_to_axis_angle(R_composed)


def axis_angle_to_quaternion(axis_angle: Union[np.ndarray, _TorchTensor]) -> np.ndarray:
    """
    Convert axis-angle to quaternion (w, x, y, z).
    
    Args:
        axis_angle: Axis-angle rotation (3,) or (N, 3)
        
    Returns:
        Quaternion (4,) or (N, 4) in (w, x, y, z) format
    """
    if isinstance(axis_angle, _TorchTensor):
        axis_angle = axis_angle.detach().cpu().numpy()
    
    if axis_angle.ndim == 1:
        axis_angle = axis_angle.reshape(1, 3)
        return_single = True
    else:
        return_single = False
    
    rot = R.from_rotvec(axis_angle)
    quat = rot.as_quat()  # Returns (x, y, z, w)
    
    # Convert to (w, x, y, z) format
    quat = np.roll(quat, 1, axis=-1)
    
    if return_single:
        return quat[0]
    return quat


def quaternion_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to axis-angle.
    
    Args:
        quaternion: Quaternion (4,) or (N, 4) in (w, x, y, z) format
        
    Returns:
        Axis-angle rotation (3,) or (N, 3)
    """
    if quaternion.ndim == 1:
        quaternion = quaternion.reshape(1, 4)
        return_single = True
    else:
        return_single = False
    
    # Convert from (w, x, y, z) to (x, y, z, w) for scipy
    quat_scipy = np.roll(quaternion, -1, axis=-1)
    
    rot = R.from_quat(quat_scipy)
    axis_angle = rot.as_rotvec()
    
    if return_single:
        return axis_angle[0]
    return axis_angle


def euler_to_axis_angle(euler: np.ndarray, order: str = 'xyz', degrees: bool = False) -> np.ndarray:
    """
    Convert Euler angles to axis-angle.
    
    Args:
        euler: Euler angles (3,) or (N, 3)
        order: Rotation order (e.g., 'xyz', 'zyx')
        degrees: If True, input is in degrees
        
    Returns:
        Axis-angle rotation (3,) or (N, 3)
    """
    if euler.ndim == 1:
        euler = euler.reshape(1, 3)
        return_single = True
    else:
        return_single = False
    
    rot = R.from_euler(order, euler, degrees=degrees)
    axis_angle = rot.as_rotvec()
    
    if return_single:
        return axis_angle[0]
    return axis_angle


def axis_angle_to_euler(axis_angle: Union[np.ndarray, _TorchTensor], 
                       order: str = 'xyz', degrees: bool = False) -> np.ndarray:
    """
    Convert axis-angle to Euler angles.
    
    Args:
        axis_angle: Axis-angle rotation (3,) or (N, 3)
        order: Rotation order (e.g., 'xyz', 'zyx')
        degrees: If True, output is in degrees
        
    Returns:
        Euler angles (3,) or (N, 3)
    """
    if isinstance(axis_angle, _TorchTensor):
        axis_angle = axis_angle.detach().cpu().numpy()
    
    if axis_angle.ndim == 1:
        axis_angle = axis_angle.reshape(1, 3)
        return_single = True
    else:
        return_single = False
    
    rot = R.from_rotvec(axis_angle)
    euler = rot.as_euler(order, degrees=degrees)
    
    if return_single:
        return euler[0]
    return euler


def compute_rotation_angle(axis_angle: Union[np.ndarray, _TorchTensor]) -> Union[float, np.ndarray]:
    """
    Compute rotation angle (in radians) from axis-angle representation.
    
    Args:
        axis_angle: Axis-angle rotation (3,) or (N, 3)
        
    Returns:
        Rotation angle in radians (scalar or (N,))
    """
    if isinstance(axis_angle, _TorchTensor):
        axis_angle = axis_angle.detach().cpu().numpy()
    
    # Angle is the norm of the axis-angle vector
    if axis_angle.ndim == 1:
        return np.linalg.norm(axis_angle)
    else:
        return np.linalg.norm(axis_angle, axis=-1)


def normalize_rotation(axis_angle: Union[np.ndarray, _TorchTensor]) -> np.ndarray:
    """
    Normalize rotation to [-π, π] range.
    
    Large axis-angle magnitudes can cause numerical issues.
    This ensures the rotation is in the canonical range.
    
    Args:
        axis_angle: Axis-angle rotation (3,) or (N, 3)
        
    Returns:
        Normalized axis-angle rotation (3,) or (N, 3)
    """
    if isinstance(axis_angle, _TorchTensor):
        axis_angle = axis_angle.detach().cpu().numpy()
    
    # Convert to rotation and back to get normalized representation
    rot = R.from_rotvec(axis_angle.reshape(-1, 3))
    return rot.as_rotvec().reshape(axis_angle.shape)