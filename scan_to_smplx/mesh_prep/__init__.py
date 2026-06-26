"""
Mesh preparation module.

Generic mesh cleaning, scaling, simplification, and the orchestrator that chains
them to prepare a COLMAP-reconstructed mesh for downstream fitting. Also exposes a
self-contained COLMAP reconstruction parser (cameras / images / points3D).

These are general-purpose geometry utilities -- they contain no fitting,
optimization, or retargeting logic.
"""

from .mesh_cleaning import MeshCleaner
from .mesh_scaling import MeshScaler
from .mesh_simplification import MeshSimplifier, simplify_mesh_file
from .colmap_parser import (
    Camera,
    Image,
    Point3D,
    COLMAPReconstruction,
    qvec2rotmat,
    rotmat2qvec,
)

__all__ = [
    'MeshCleaner',
    'MeshScaler',
    'MeshSimplifier',
    'simplify_mesh_file',
    'Camera',
    'Image',
    'Point3D',
    'COLMAPReconstruction',
    'qvec2rotmat',
    'rotmat2qvec',
]
