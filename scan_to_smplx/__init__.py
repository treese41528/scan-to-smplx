"""
scan_to_smplx - Open building blocks for photogrammetry-based 3D human capture.

This is a small, openly-released subset of a larger 3D human avatar pipeline. It
covers the *foundational* stages that turn multi-view video into a clean mesh, and
a minimal reference for registering that mesh to the SMPL-X body model:

    video  ->  frames + camera metadata        (scan_to_smplx.preprocessing)
           ->  (optional) subject masks         (scan_to_smplx.preprocessing)
           ->  COLMAP reconstruction            (scan_to_smplx.colmap)
           ->  point-cloud / mesh cleanup       (scan_to_smplx.colmap.tools, scan_to_smplx.mesh_prep)
           ->  view results in the browser      (scan_to_smplx.viewers)

For a basic COLMAP-scan -> SMPL-X fit, see examples/fit_smplx_basic.py.

NOTE: The advanced fitting, texture, rigging, and motion-retargeting components of
the full pipeline are not part of this release.

Modules:
    preprocessing: Video frame extraction, camera metadata, SAM3 masking
    colmap:        COLMAP reconstruction wrapper + point-cloud/PLY tools
    mesh_prep:     Generic mesh cleaning / scaling / simplification + COLMAP parsing
    utils:         Pure math helpers (rotations, coordinate transforms, camera math)
    viewers:       Browser-based PLY viewers (Flask + Three.js)
"""

__version__ = "0.1.0"
__author__ = "Tim Reese"
