"""
Preprocessing Module

Tools for preparing video/image data for reconstruction:
- extract_video_frames: Extract frames from video with rotation handling
- extract_video_metadata: Extract camera metadata (focal length, resolution)
- mask_pipeline: Generate segmentation masks using SAM

Example:
    from scan_to_smplx.preprocessing import (
        extract_frames,
        extract_metadata, 
        get_video_info,
    )
    
    # Extract frames from video
    extract_frames("video.mov", "frames/", fps=2)
    
    # Get camera metadata
    metadata = extract_metadata("video.mov")
    
    # Get video info (resolution, rotation, fps)
    info = get_video_info("video.mov")
"""

from .extract_video_frames import extract_frames, get_video_info, VideoInfo
from .extract_video_metadata import extract_metadata, estimate_intrinsics

__all__ = [
    'extract_frames',
    'get_video_info',
    'VideoInfo',
    'extract_metadata',
    'estimate_intrinsics',
]