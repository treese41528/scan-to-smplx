"""General-purpose utilities for camera operations, coordinate transforms, and mesh alignment.

This module provides utilities that work with any 3D reconstruction system,
not just COLMAP.
"""

# Coordinate system conversions
from .coordinate_transforms import (
    colmap_to_opengl,
    opengl_to_colmap,
    colmap_to_smpl_coords,
    smpl_to_colmap_coords,
)

# Camera transformations (extrinsics-only)
from .camera_utils import (
    world_to_camera,
    camera_to_world,
    get_camera_center,
    look_at_matrix,
)

# Camera projection (full pipeline with intrinsics)
from .camera_projection import (
    CameraProjector,
    sample_texture,
    create_camera_from_colmap,
)

# Mesh alignment and registration
from .mesh_alignment import (
    align_reconstruction_to_smpl,
    procrustes_alignment,
    apply_transform,
    compute_alignment_error,
)

# Rotation utilities
from .rotations import (
    axis_angle_to_rotation_matrix,
    rotation_matrix_to_axis_angle,
    compose_rotations,
    axis_angle_to_quaternion,
    quaternion_to_axis_angle,
    euler_to_axis_angle,
    axis_angle_to_euler,
    compute_rotation_angle,
    normalize_rotation,
)

__all__ = [
    # Coordinate transforms
    'colmap_to_opengl',
    'opengl_to_colmap',
    'colmap_to_smpl_coords',
    'smpl_to_colmap_coords',
    
    # Camera utilities (extrinsics-only)
    'world_to_camera',
    'camera_to_world',
    'get_camera_center',
    'look_at_matrix',
    
    # Camera projection (full pipeline)
    'CameraProjector',
    'sample_texture',
    'create_camera_from_colmap',
    
    # Mesh alignment
    'align_reconstruction_to_smpl',
    'procrustes_alignment',
    'apply_transform',
    'compute_alignment_error',
    
    # Rotation utilities
    'axis_angle_to_rotation_matrix',
    'rotation_matrix_to_axis_angle',
    'compose_rotations',
    'axis_angle_to_quaternion',
    'quaternion_to_axis_angle',
    'euler_to_axis_angle',
    'axis_angle_to_euler',
    'compute_rotation_angle',
    'normalize_rotation',
]