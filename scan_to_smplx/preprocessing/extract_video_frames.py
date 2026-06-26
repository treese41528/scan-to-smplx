#!/usr/bin/env python3
"""
extract_video_frames.py — Extract frames from video with target frame count

Extracts evenly-spaced frames from a video to achieve a target frame count,
useful for COLMAP reconstruction where you need good coverage but not every frame.

Features:
- Target frame count (e.g., 300-800 frames regardless of video length)
- Automatic rotation handling (iPhone portrait videos)
- Multiple quality presets
- Frame overlap calculation for COLMAP

Usage:
    # Extract ~500 frames
    python extract_video_frames.py video.mov --frames 500
    
    # Extract with specific output directory
    python extract_video_frames.py video.mov --frames 400 --output data/project
    
    # Extract every Nth frame
    python extract_video_frames.py video.mov --every 3
    
    # Quality presets for COLMAP
    python extract_video_frames.py video.mov --preset colmap_fast    # ~200 frames
    python extract_video_frames.py video.mov --preset colmap_medium  # ~400 frames
    python extract_video_frames.py video.mov --preset colmap_high    # ~800 frames

Requirements:
    pip install opencv-python
    ffmpeg (optional, for metadata extraction)
"""

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import cv2


@dataclass
class VideoInfo:
    """Video metadata."""
    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    rotation: int = 0
    codec: str = ""
    
    @property
    def display_width(self) -> int:
        """Width after rotation correction."""
        if abs(self.rotation) in [90, 270]:
            return self.height
        return self.width
    
    @property
    def display_height(self) -> int:
        """Height after rotation correction."""
        if abs(self.rotation) in [90, 270]:
            return self.width
        return self.height


def get_video_info(video_path: Path) -> VideoInfo:
    """Extract video information using OpenCV and ffprobe."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    cap.release()
    
    # Try to get rotation from ffprobe
    rotation = 0
    codec = ""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", 
             "-show_streams", "-show_format", str(video_path)],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            for stream in data.get("streams", []):
                if stream.get("codec_type") == "video":
                    codec = stream.get("codec_name", "")
                    # Check for rotation in side_data_list
                    for side_data in stream.get("side_data_list", []):
                        if "rotation" in side_data:
                            rotation = int(side_data["rotation"])
                    # Also check tags
                    tags = stream.get("tags", {})
                    if "rotate" in tags:
                        rotation = int(tags["rotate"])
    except (FileNotFoundError, json.JSONDecodeError):
        pass  # ffprobe not available
    
    return VideoInfo(
        path=video_path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration,
        rotation=rotation,
        codec=codec
    )


def calculate_frame_indices(
    total_frames: int,
    target_frames: Optional[int] = None,
    every_n: Optional[int] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None
) -> List[int]:
    """
    Calculate which frame indices to extract.
    
    Args:
        total_frames: Total frames in video
        target_frames: Target number of frames to extract
        every_n: Extract every Nth frame
        start_frame: First frame to consider (0-indexed)
        end_frame: Last frame to consider (exclusive)
    
    Returns:
        List of frame indices to extract
    """
    if end_frame is None:
        end_frame = total_frames
    
    available_frames = end_frame - start_frame
    
    if every_n is not None:
        # Extract every Nth frame
        indices = list(range(start_frame, end_frame, every_n))
    elif target_frames is not None:
        if target_frames >= available_frames:
            # Extract all frames
            indices = list(range(start_frame, end_frame))
        else:
            # Evenly distribute target_frames across the range
            step = available_frames / target_frames
            indices = [start_frame + int(i * step) for i in range(target_frames)]
    else:
        # Default: all frames
        indices = list(range(start_frame, end_frame))
    
    return indices


def extract_frames(
    video_path: Path,
    output_dir: Path,
    frame_indices: List[int],
    apply_rotation_fix: bool = True,
    rotation: int = 0,
    jpeg_quality: int = 95,
    filename_pattern: str = "frame_{:04d}.jpg",
    verbose: bool = True
) -> List[Path]:
    """
    Extract specific frames from video using ffmpeg (handles rotation properly).
    
    Args:
        video_path: Path to video file
        output_dir: Output directory for frames
        frame_indices: List of frame indices to extract
        apply_rotation_fix: Apply rotation correction (ffmpeg does this automatically)
        rotation: Rotation angle (unused - ffmpeg auto-rotates)
        jpeg_quality: JPEG quality (0-100)
        filename_pattern: Pattern for output filenames (1-indexed)
        verbose: Show progress
    
    Returns:
        List of saved frame paths
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Method 1: Use ffmpeg with select filter for specific frames
    # This is cleaner and handles rotation automatically
    
    if len(frame_indices) == 0:
        return []
    
    total_to_extract = len(frame_indices)
    
    # For small frame counts or sparse selection, extract individually
    # For dense extraction, use ffmpeg's select filter
    
    # Check if frames are roughly evenly spaced (use ffmpeg -r method)
    if len(frame_indices) > 1:
        gaps = [frame_indices[i+1] - frame_indices[i] for i in range(len(frame_indices)-1)]
        avg_gap = sum(gaps) / len(gaps)
        is_even = all(abs(g - avg_gap) <= 1 for g in gaps)
    else:
        is_even = True
        avg_gap = 1
    
    saved_paths = []
    
    if is_even and avg_gap >= 1:
        # Use ffmpeg with frame rate reduction - much faster
        if verbose:
            print(f"Extracting {total_to_extract} frames using ffmpeg...")
        
        # Create temporary output with ffmpeg pattern
        temp_pattern = output_dir / "frame_%04d.jpg"
        
        # Calculate the frame step
        step = int(round(avg_gap)) if avg_gap > 1 else 1
        
        # Use select filter to pick every Nth frame
        if step > 1:
            select_filter = f"select=not(mod(n\\,{step}))"
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-vf", select_filter,
                "-vsync", "vfr",
                "-q:v", str(max(1, min(31, (100 - jpeg_quality) * 31 // 100 + 1))),
                "-start_number", "1",
                str(temp_pattern)
            ]
        else:
            # Extract all frames
            cmd = [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-q:v", str(max(1, min(31, (100 - jpeg_quality) * 31 // 100 + 1))),
                "-start_number", "1",
                str(temp_pattern)
            ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                if verbose:
                    print(f"  ffmpeg failed, falling back to OpenCV...")
                return extract_frames_opencv(
                    video_path, output_dir, frame_indices, 
                    rotation, jpeg_quality, filename_pattern, verbose
                )
            
            # Collect saved files
            saved_paths = sorted(output_dir.glob("frame_*.jpg"))[:total_to_extract]
            
            if verbose:
                print(f"  Extracted {len(saved_paths)} frames")
                
        except FileNotFoundError:
            if verbose:
                print("  ffmpeg not found, falling back to OpenCV...")
            return extract_frames_opencv(
                video_path, output_dir, frame_indices,
                rotation, jpeg_quality, filename_pattern, verbose
            )
    else:
        # Sparse frame selection - use OpenCV with rotation fix
        return extract_frames_opencv(
            video_path, output_dir, frame_indices,
            rotation, jpeg_quality, filename_pattern, verbose
        )
    
    return saved_paths


def extract_frames_opencv(
    video_path: Path,
    output_dir: Path,
    frame_indices: List[int],
    rotation: int = 0,
    jpeg_quality: int = 95,
    filename_pattern: str = "frame_{:04d}.jpg",
    verbose: bool = True
) -> List[Path]:
    """
    Extract specific frames using OpenCV (fallback method).
    Manually applies rotation if needed.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    
    # Get actual frame dimensions from first frame
    ret, test_frame = cap.read()
    if ret:
        actual_h, actual_w = test_frame.shape[:2]
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to beginning
    else:
        actual_h, actual_w = 1080, 1920
    
    saved_paths = []
    frame_set = set(frame_indices)
    
    total_to_extract = len(frame_indices)
    extracted = 0
    
    if verbose:
        print(f"Extracting {total_to_extract} frames with OpenCV...")
        if rotation != 0:
            print(f"  Applying rotation: {rotation}°")
    
    frame_idx = 0
    output_idx = 1
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_idx in frame_set:
            # Apply rotation based on metadata
            if rotation == 90 or rotation == -270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif rotation == -90 or rotation == 270:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif rotation == 180 or rotation == -180:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            
            filename = filename_pattern.format(output_idx)
            output_path = output_dir / filename
            cv2.imwrite(str(output_path), frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            saved_paths.append(output_path)
            
            extracted += 1
            output_idx += 1
            
            if verbose and extracted % 50 == 0:
                print(f"  Extracted {extracted}/{total_to_extract} frames...")
        
        frame_idx += 1
    
    cap.release()
    
    if verbose:
        print(f"  Done! Extracted {extracted} frames")
    
    return saved_paths


def get_preset_config(preset: str, total_frames: int, fps: float) -> Dict[str, Any]:
    """Get configuration for a preset."""
    presets = {
        # COLMAP presets - balance coverage with processing time
        "colmap_fast": {
            "target_frames": 200,
            "description": "Fast COLMAP (~200 frames, quick reconstruction)"
        },
        "colmap_medium": {
            "target_frames": 400,
            "description": "Medium COLMAP (~400 frames, good quality)"
        },
        "colmap_high": {
            "target_frames": 800,
            "description": "High quality COLMAP (~800 frames, detailed)"
        },
        "colmap_extreme": {
            "target_frames": 1500,
            "description": "Maximum detail COLMAP (~1500 frames)"
        },
        
        # FPS-based presets
        "1fps": {
            "every_n": max(1, int(fps)),
            "description": f"~1 frame per second ({int(fps)} frame interval)"
        },
        "2fps": {
            "every_n": max(1, int(fps / 2)),
            "description": f"~2 frames per second"
        },
        "5fps": {
            "every_n": max(1, int(fps / 5)),
            "description": f"~5 frames per second"
        },
        "10fps": {
            "every_n": max(1, int(fps / 10)),
            "description": f"~10 frames per second"
        },
        
        # All frames
        "all": {
            "target_frames": total_frames,
            "description": "Extract all frames"
        }
    }
    
    if preset not in presets:
        available = ", ".join(presets.keys())
        raise SystemExit(f"Unknown preset: {preset}\nAvailable: {available}")
    
    return presets[preset]


def save_extraction_info(
    output_dir: Path,
    video_info: VideoInfo,
    frame_indices: List[int],
    saved_paths: List[Path],
    args: argparse.Namespace
) -> Path:
    """Save extraction metadata to JSON."""
    
    # Calculate effective FPS (frames extracted per second of video)
    if len(saved_paths) > 1 and video_info.duration_seconds > 0:
        effective_fps = len(saved_paths) / video_info.duration_seconds
    else:
        effective_fps = video_info.fps
    
    # Calculate overlap info for COLMAP
    if len(frame_indices) > 1:
        avg_frame_gap = (frame_indices[-1] - frame_indices[0]) / (len(frame_indices) - 1)
        seconds_between_frames = avg_frame_gap / video_info.fps
    else:
        avg_frame_gap = 0
        seconds_between_frames = 0
    
    info = {
        "source_video": {
            "path": str(video_info.path),
            "name": video_info.path.name,
            "encoded_width": video_info.width,
            "encoded_height": video_info.height,
            "display_width": video_info.display_width,
            "display_height": video_info.display_height,
            "rotation": video_info.rotation,
            "fps": round(video_info.fps, 3),
            "total_frames": video_info.total_frames,
            "duration_seconds": round(video_info.duration_seconds, 2),
            "codec": video_info.codec
        },
        "extraction": {
            "frames_extracted": len(saved_paths),
            "effective_fps": round(effective_fps, 2),
            "avg_frame_gap": round(avg_frame_gap, 2),
            "seconds_between_frames": round(seconds_between_frames, 3),
            "rotation_applied": video_info.rotation if args.auto_rotate else 0,
            "jpeg_quality": args.quality
        },
        "parameters": {
            "target_frames": args.frames,
            "every_n": args.every,
            "preset": args.preset,
            "start_frame": args.start,
            "end_frame": args.end
        },
        "frames": [
            {
                "output_name": p.name,
                "source_index": frame_indices[i]
            }
            for i, p in enumerate(saved_paths)
        ]
    }
    
    output_path = output_dir / "frame_info.json"
    with open(output_path, "w") as f:
        json.dump(info, f, indent=2)
    
    # Create image_list.txt for COLMAP (just filenames, one per line)
    image_list_path = output_dir / "image_list.txt"
    with open(image_list_path, "w") as f:
        for p in saved_paths:
            f.write(f"{p.name}\n")
    
    return output_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract frames from video with target frame count",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Extract ~500 frames evenly spaced
    python extract_video_frames.py video.mov --frames 500
    
    # Extract every 3rd frame
    python extract_video_frames.py video.mov --every 3
    
    # Use COLMAP preset
    python extract_video_frames.py video.mov --preset colmap_medium
    
    # Extract to specific directory with custom pattern
    python extract_video_frames.py video.mov -o data/frames -f 400 --pattern "img_{:06d}.jpg"
    
    # Extract frames 100-500 from video
    python extract_video_frames.py video.mov --start 100 --end 500

Presets:
    colmap_fast    : ~200 frames (quick reconstruction)
    colmap_medium  : ~400 frames (good quality)
    colmap_high    : ~800 frames (detailed)
    colmap_extreme : ~1500 frames (maximum detail)
    1fps, 2fps, 5fps, 10fps : Extract at specific frame rates
    all            : Extract every frame
"""
    )
    
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="Output directory (default: same location as video, named after video)")
    
    # Frame selection (mutually exclusive)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("-f", "--frames", type=int, default=None,
                       help="Target number of frames to extract")
    group.add_argument("-e", "--every", type=int, default=None,
                       help="Extract every Nth frame")
    group.add_argument("-p", "--preset", type=str, default=None,
                       help="Use a preset (colmap_fast, colmap_medium, colmap_high, 1fps, etc.)")
    
    # Range selection
    parser.add_argument("--start", type=int, default=0,
                        help="Start frame index (0-indexed)")
    parser.add_argument("--end", type=int, default=None,
                        help="End frame index (exclusive)")
    
    # Output options
    parser.add_argument("--pattern", type=str, default="frame_{:04d}.jpg",
                        help="Output filename pattern (default: frame_{:04d}.jpg)")
    parser.add_argument("-q", "--quality", type=int, default=95,
                        help="JPEG quality 0-100 (default: 95)")
    parser.add_argument("--no-rotate", dest="auto_rotate", action="store_false",
                        help="Don't apply rotation correction")
    
    # Utility
    parser.add_argument("--info-only", action="store_true",
                        help="Just show video info, don't extract")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress output")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    video_path = args.video.resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")
    
    # Get video info
    print(f"Video: {video_path.name}")
    video_info = get_video_info(video_path)
    
    print(f"  Resolution: {video_info.width}x{video_info.height}", end="")
    if video_info.rotation:
        print(f" (rotation: {video_info.rotation}° → {video_info.display_width}x{video_info.display_height})")
    else:
        print()
    print(f"  Duration:   {video_info.duration_seconds:.1f}s at {video_info.fps:.2f} fps")
    print(f"  Frames:     {video_info.total_frames}")
    if video_info.codec:
        print(f"  Codec:      {video_info.codec}")
    
    if args.info_only:
        return
    
    # Determine output directory
    if args.output:
        base_dir = args.output.resolve()
    else:
        base_dir = video_path.parent / video_path.stem
    
    # Frames go in frames/ subdirectory to keep COLMAP happy
    output_dir = base_dir / "frames"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Apply preset if specified
    target_frames = args.frames
    every_n = args.every
    
    if args.preset:
        preset_config = get_preset_config(args.preset, video_info.total_frames, video_info.fps)
        print(f"\nPreset: {args.preset} - {preset_config['description']}")
        target_frames = preset_config.get("target_frames", target_frames)
        every_n = preset_config.get("every_n", every_n)
    
    # Default: colmap_medium if nothing specified
    if target_frames is None and every_n is None:
        print("\nNo frame count specified, using default (~400 frames)")
        target_frames = 400
    
    # Calculate frame indices
    frame_indices = calculate_frame_indices(
        total_frames=video_info.total_frames,
        target_frames=target_frames,
        every_n=every_n,
        start_frame=args.start,
        end_frame=args.end
    )
    
    print(f"\nExtracting {len(frame_indices)} frames to: {output_dir}/")
    
    # Calculate and show frame interval info
    if len(frame_indices) > 1:
        avg_gap = (frame_indices[-1] - frame_indices[0]) / (len(frame_indices) - 1)
        seconds_gap = avg_gap / video_info.fps
        effective_fps = 1 / seconds_gap if seconds_gap > 0 else video_info.fps
        print(f"  Frame interval: ~{avg_gap:.1f} frames ({seconds_gap:.3f}s, ~{effective_fps:.1f} effective fps)")
        
        # COLMAP overlap recommendation
        if seconds_gap > 0.5:
            print(f"  ⚠️  Warning: Large gap between frames ({seconds_gap:.2f}s)")
            print(f"      COLMAP recommends <0.5s between frames for good overlap")
    
    # Extract frames
    saved_paths = extract_frames(
        video_path=video_path,
        output_dir=output_dir,
        frame_indices=frame_indices,
        apply_rotation_fix=args.auto_rotate,
        rotation=video_info.rotation,
        jpeg_quality=args.quality,
        filename_pattern=args.pattern,
        verbose=not args.quiet
    )
    
    # Save metadata to base directory (not frames/)
    info_path = save_extraction_info(base_dir, video_info, frame_indices, saved_paths, args)
    
    print(f"\n✅ Extraction complete!")
    print(f"   Frames: {len(saved_paths)}")
    print(f"   Output: {output_dir}/")
    print(f"   Info:   {base_dir}/{info_path.name}, image_list.txt")
    
    # Show next steps
    print(f"\n📋 Next steps:")
    print(f"   1. Run SAM3 segmentation:")
    print(f"      python mask_pipeline_sam3.py --input {output_dir} --output {base_dir} --prompt \"person\" --colmap_masks")
    print(f"   2. Run COLMAP reconstruction:")
    print(f"      python run_colmap_reconstruction.py --images {output_dir} --masks {base_dir}/masks")


if __name__ == "__main__":
    main()