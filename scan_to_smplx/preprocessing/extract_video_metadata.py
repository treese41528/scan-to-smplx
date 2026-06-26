#!/usr/bin/env python3
"""
extract_video_metadata.py — Extract metadata from video files

Extracts camera info, resolution, fps, rotation, GPS, and other metadata
useful for 3D reconstruction pipelines.

IMPORTANT: This script reads the ACTUAL focal length from video EXIF metadata
rather than assuming based on device model. This correctly handles:
- Main camera (typically 24-26mm equiv)
- Ultra-wide camera (typically 13-14mm equiv)  
- Telephoto camera (typically 52-77mm equiv)

Usage:
    python extract_video_metadata.py video.mov
    python extract_video_metadata.py video.mov --output metadata.json
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Optional


def run_ffprobe(video_path: Path) -> Dict[str, Any]:
    """Run ffprobe and return parsed JSON output."""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_streams", "-show_format",
        str(video_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    
    return json.loads(result.stdout)


def run_exiftool(video_path: Path) -> Dict[str, str]:
    """Run exiftool and return parsed output as dict."""
    try:
        cmd = ["exiftool", str(video_path)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return {}
        
        # Parse exiftool output (Key : Value format)
        metadata = {}
        for line in result.stdout.split('\n'):
            if ':' in line:
                key, _, value = line.partition(':')
                metadata[key.strip()] = value.strip()
        return metadata
    except FileNotFoundError:
        # exiftool not installed
        return {}


def parse_iso6709(location_str: str) -> Optional[Dict[str, float]]:
    """Parse ISO 6709 location string (e.g., '+40.4260-086.9151+191.223/')."""
    if not location_str:
        return None
    
    import re
    # Pattern: +/-lat+/-lon+/-alt/
    match = re.match(r'([+-][\d.]+)([+-][\d.]+)([+-][\d.]+)?/?', location_str)
    if match:
        lat, lon, alt = match.groups()
        result = {
            "latitude": float(lat),
            "longitude": float(lon)
        }
        if alt:
            result["altitude_m"] = float(alt)
        return result
    return None


def extract_metadata(video_path: Path) -> Dict[str, Any]:
    """Extract all relevant metadata from video file."""
    
    probe = run_ffprobe(video_path)
    exif = run_exiftool(video_path)
    
    # Find video stream
    video_stream = None
    for stream in probe.get("streams", []):
        if stream.get("codec_type") == "video":
            video_stream = stream
            break
    
    if not video_stream:
        raise RuntimeError("No video stream found")
    
    format_info = probe.get("format", {})
    format_tags = format_info.get("tags", {})
    stream_tags = video_stream.get("tags", {})
    
    # Parse frame rate
    fps_str = video_stream.get("r_frame_rate", "30/1")
    if "/" in fps_str:
        num, den = map(int, fps_str.split("/"))
        fps = num / den if den else 30.0
    else:
        fps = float(fps_str)
    
    # Get rotation
    rotation = int(stream_tags.get("rotate", 0))
    
    # Check side_data for rotation matrix
    for side_data in video_stream.get("side_data_list", []):
        if side_data.get("side_data_type") == "Display Matrix":
            rotation = abs(int(side_data.get("rotation", rotation)))
    
    # Determine actual frame dimensions after rotation
    width = video_stream.get("width", 0)
    height = video_stream.get("height", 0)
    
    if rotation in [90, 270]:
        frame_width, frame_height = height, width
    else:
        frame_width, frame_height = width, height
    
    # Camera info
    make = format_tags.get("com.apple.quicktime.make", exif.get("Make", ""))
    model = format_tags.get("com.apple.quicktime.model", exif.get("Model", ""))
    software = format_tags.get("com.apple.quicktime.software", exif.get("Software", ""))
    
    # Lens info from exiftool
    lens_model = exif.get("Camera Lens Model", "")
    
    # Get ACTUAL focal length from EXIF (this is the key fix!)
    focal_35mm = None
    
    # Try exiftool first (most reliable for Apple videos)
    focal_35mm_str = exif.get("Camera Focal Length 35mm Equivalent", "")
    if focal_35mm_str:
        try:
            focal_35mm = int(focal_35mm_str)
        except ValueError:
            pass
    
    # Try ffprobe format tags
    if not focal_35mm:
        for key in format_tags:
            if "focal" in key.lower() and "35mm" in key.lower():
                try:
                    focal_35mm = int(format_tags[key])
                    break
                except ValueError:
                    pass
    
    # GPS
    location_str = format_tags.get("com.apple.quicktime.location.ISO6709", "")
    gps = parse_iso6709(location_str)
    
    # Creation time
    creation_time = format_tags.get("com.apple.quicktime.creationdate", 
                                    format_tags.get("creation_time", ""))
    
    # Duration
    duration = float(video_stream.get("duration", format_info.get("duration", 0)))
    nb_frames = int(video_stream.get("nb_frames", 0))
    
    metadata = {
        "file": {
            "path": str(video_path.resolve()),
            "name": video_path.name,
            "size_bytes": int(format_info.get("size", 0)),
            "format": format_info.get("format_name", ""),
        },
        "video": {
            "codec": video_stream.get("codec_name", ""),
            "profile": video_stream.get("profile", ""),
            "encoded_width": width,
            "encoded_height": height,
            "rotation_degrees": rotation,
            "frame_width": frame_width,
            "frame_height": frame_height,
            "fps": round(fps, 3),
            "duration_seconds": round(duration, 3),
            "total_frames": nb_frames,
            "bit_rate": int(video_stream.get("bit_rate", 0)),
            "pix_fmt": video_stream.get("pix_fmt", ""),
            "color_space": video_stream.get("color_space", ""),
        },
        "camera": {
            "make": make,
            "model": model,
            "software": software,
            "lens_model": lens_model,
            "focal_length_35mm_equiv": focal_35mm,
        },
        "location": gps,
        "creation_time": creation_time,
    }
    
    # Add estimated camera intrinsics
    intrinsics = estimate_intrinsics(model, frame_width, frame_height, focal_35mm, lens_model)
    if intrinsics:
        metadata["estimated_intrinsics"] = intrinsics
    
    return metadata


def estimate_intrinsics(
    model: str, 
    width: int, 
    height: int, 
    focal_35mm: Optional[int] = None,
    lens_model: str = ""
) -> Optional[Dict[str, Any]]:
    """Estimate camera intrinsics from EXIF focal length or device model.
    
    Priority:
    1. Use actual focal_35mm from EXIF (most accurate)
    2. Fall back to device model lookup (less accurate, assumes main camera)
    
    Formula: focal_pixels = (focal_35mm / 35) * max(width, height)
    
    This is based on COLMAP's own calculation:
        focal_length_pixels = focal_length_35mm_equiv / 35.0 * max(width, height)
    """
    
    max_dim = max(width, height)
    
    # PRIORITY 1: Use actual EXIF focal length (handles all lenses correctly!)
    if focal_35mm and focal_35mm > 0:
        focal_pixels = (focal_35mm / 35.0) * max_dim
        
        # Determine lens type from focal length
        if focal_35mm <= 16:
            lens_type = "ultra-wide"
        elif focal_35mm <= 30:
            lens_type = "wide (main)"
        elif focal_35mm <= 60:
            lens_type = "standard/portrait"
        else:
            lens_type = "telephoto"
        
        return {
            "focal_length_35mm_equiv": focal_35mm,
            "estimated_focal_pixels": round(focal_pixels, 1),
            "principal_point": [round(width / 2, 1), round(height / 2, 1)],
            "lens_type": lens_type,
            "lens_model": lens_model,
            "source": "EXIF",
            "note": "Focal length from video EXIF metadata. This is the actual lens used."
        }
    
    # PRIORITY 2: Fall back to device model lookup (assumes main camera!)
    # Known iPhone focal lengths (35mm equivalent) for MAIN camera only
    # WARNING: This does NOT handle ultra-wide or telephoto!
    iphone_main_camera_focal_35mm = {
        "iPhone 16 Plus": 26,
        "iPhone 16 Pro": 24,
        "iPhone 16 Pro Max": 24,
        "iPhone 16": 26,
        "iPhone 15 Plus": 26,
        "iPhone 15 Pro": 24,
        "iPhone 15 Pro Max": 24,
        "iPhone 15": 26,
        "iPhone 14 Plus": 26,
        "iPhone 14 Pro": 24,
        "iPhone 14 Pro Max": 24,
        "iPhone 14": 26,
        "iPhone 13 Pro": 26,
        "iPhone 13 Pro Max": 26,
        "iPhone 13": 26,
        "iPhone 12 Pro": 26,
        "iPhone 12": 26,
        "iPhone 11 Pro": 26,
        "iPhone 11": 26,
    }
    
    fallback_focal_35mm = None
    for device, focal in iphone_main_camera_focal_35mm.items():
        if device.lower() in model.lower():
            fallback_focal_35mm = focal
            break
    
    if not fallback_focal_35mm:
        return None
    
    focal_pixels = (fallback_focal_35mm / 35.0) * max_dim
    
    return {
        "focal_length_35mm_equiv": fallback_focal_35mm,
        "estimated_focal_pixels": round(focal_pixels, 1),
        "principal_point": [round(width / 2, 1), round(height / 2, 1)],
        "lens_type": "wide (main) - ASSUMED",
        "source": "device_model_lookup",
        "warning": "⚠️ EXIF focal length not found! Assuming MAIN camera. "
                   "If you used ultra-wide (0.5x) or telephoto (2x/3x), this estimate is WRONG. "
                   "Install exiftool for accurate focal length: sudo apt install libimage-exiftool-perl"
    }


def main():
    parser = argparse.ArgumentParser(description="Extract video metadata")
    parser.add_argument("video", help="Video file path")
    parser.add_argument("--output", "-o", help="Output JSON file (default: print to stdout)")
    parser.add_argument("--compact", action="store_true", help="Compact JSON output")
    
    args = parser.parse_args()
    
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: File not found: {video_path}", file=sys.stderr)
        sys.exit(1)
    
    try:
        metadata = extract_metadata(video_path)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    
    indent = None if args.compact else 2
    json_str = json.dumps(metadata, indent=indent)
    
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json_str)
        print(f"Saved: {output_path}")
    else:
        print(json_str)


if __name__ == "__main__":
    main()