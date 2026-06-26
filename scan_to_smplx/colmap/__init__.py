"""
COLMAP Reconstruction Module

Provides tools for multi-view stereo reconstruction using COLMAP:
- Full reconstruction pipeline (sparse + dense)
- Camera initialization from video metadata
- Point cloud cleaning and processing
- PLY file inspection

Example:
    from scan_to_smplx.colmap import ColmapConfig, run_pipeline
    from scan_to_smplx.colmap.tools import load_ply, inspect_ply
    
    config = ColmapConfig(
        workspace="data/project/colmap_workspace",
        images_dir="data/project/frames",
        masks_dir="data/project/masks",
        quality_preset="high"
    )
    run_pipeline(config)
"""

from .run_colmap_reconstruction import ColmapConfig, run_pipeline, StatsTracker

__all__ = [
    'ColmapConfig',
    'run_pipeline', 
    'StatsTracker',
]