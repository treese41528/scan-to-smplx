#!/usr/bin/env python3
"""
mask_pipeline_sam3_center_v3.py — SAM-3 Center Object Segmentation Pipeline

Simplified pipeline using SAM-3's text prompting and video tracking to segment
the center object in a video sequence.

v3 Changes:
- Added --colmap_masks flag for COLMAP-compatible mask naming
- Masks named frame_0001.jpg.png (COLMAP format) or frame_0001_mask.png (default)

Example:
python mask_pipeline_sam3_center_v3.py \
  --input /path/to/video.mov --prompt "person" \
  --colmap_masks  # For COLMAP-compatible naming

Requirements:
  # SAM 3 (Meta AI) is installed from source -- there is no `sam3` PyPI package:
  #   git clone https://github.com/facebookresearch/sam3.git
  #   cd sam3 && pip install -e .
  # The SAM 3 checkpoints are gated on Hugging Face: request access at
  #   https://huggingface.co/facebook/sam3 (accept the SAM License), then:
  #   huggingface-cli login
  # See CREDITS.md for license and attribution details.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
from scipy import ndimage
from tqdm import tqdm
import cv2
import torch

# ---------------- SAM3 imports ----------------
try:
    from sam3.model_builder import build_sam3_image_model, build_sam3_video_predictor
    from sam3.model.sam3_image_processor import Sam3Processor
    SAM3_AVAILABLE = True
except ImportError as e:
    raise SystemExit(
        f"Missing SAM 3: {e}\n"
        "SAM 3 (Meta AI) installs from source -- there is no `sam3` PyPI package:\n"
        "  git clone https://github.com/facebookresearch/sam3.git\n"
        "  cd sam3 && pip install -e .\n"
        "Checkpoints are gated on Hugging Face -- request access at\n"
        "  https://huggingface.co/facebook/sam3  then run: huggingface-cli login\n"
        "See CREDITS.md for details."
    )


# -------------- CLI -------------------
def parse_args():
    ap = argparse.ArgumentParser(description="SAM-3 Center Object Segmentation")

    # Required - input can be folder of frames OR video file
    ap.add_argument("--input", required=True, 
                    help="Video file (.mp4, .mov, etc.) or folder of frames")
    ap.add_argument("--output_dir", "--output", dest="output_dir", default=None,
                    help="Output directory (default: auto-generated from video name)")

    # SAM3 prompting
    ap.add_argument("--prompt", default="person", 
                    help="Text prompt for segmentation (e.g., 'person', 'object', 'subject')")
    ap.add_argument("--use_center_point", action="store_true",
                    help="Use center point prompt instead of text (for any object)")
    ap.add_argument("--center_box_ratio", type=float, default=0.5,
                    help="Ratio of image to use for center box (0.3-0.8)")

    # Video predictor options
    ap.add_argument("--chunk_size", type=int, default=100, 
                    help="Frames per chunk (0=process all at once)")
    ap.add_argument("--force_image_mode", action="store_true", 
                    help="Use image predictor instead of video")

    # Post-processing
    ap.add_argument("--close_ksize", type=int, default=3, 
                    help="Morphological closing kernel size")
    ap.add_argument("--open_ksize", type=int, default=0, 
                    help="Morphological opening kernel size")
    ap.add_argument("--min_keep_area", type=int, default=600, 
                    help="Minimum component area to keep")
    ap.add_argument("--max_hole_area", type=int, default=5000, 
                    help="Maximum hole area to fill")
    ap.add_argument("--score_threshold", type=float, default=0.5,
                    help="Minimum confidence score for detections")

    # Output
    ap.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    ap.add_argument("--save_png", action="store_true", help="Save mask PNGs")
    ap.add_argument("--save_video", action="store_true", default=True,
                    help="Save mask and foreground videos (default: True)")
    ap.add_argument("--video_fps", type=float, default=0,
                    help="Output video FPS (default: use source video fps)")
    ap.add_argument("--colmap_masks", action="store_true",
                    help="Name masks for COLMAP: {frame}.jpg.png instead of {frame}_mask.png")
    ap.add_argument("--debug", action="store_true", help="Save debug visualizations")
    ap.add_argument("--max_frames", type=int, default=0, 
                    help="Max frames to process (0=all, use for debugging)")

    return ap.parse_args()


# -------------- Utilities ----------------
def is_video_file(path: Path) -> bool:
    """Check if path is a video file."""
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
    return path.is_file() and path.suffix.lower() in video_exts


def load_frame_paths(input_dir: Path) -> List[Path]:
    """Load and sort all image frame paths from directory."""
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    frames = [p for p in sorted(input_dir.iterdir()) 
              if p.suffix.lower() in exts and not p.name.startswith('.')]
    # Filter out masks/foreground subdirectories
    frames = [f for f in frames if f.parent == input_dir]
    if not frames:
        raise SystemExit(f"No image frames found in {input_dir}")
    return frames


def convert_mov_to_mp4(mov_path: Path) -> Path:
    """Convert .mov to .mp4 in same directory."""
    mp4_path = mov_path.with_suffix('.mp4')
    if mp4_path.exists():
        print(f"MP4 already exists: {mp4_path}")
        return mp4_path
    
    print(f"Converting {mov_path.name} to MP4...")
    cmd = [
        "ffmpeg", "-y",
        "-i", str(mov_path),
        "-c:v", "libx264", "-crf", "18",
        "-c:a", "aac", "-b:a", "192k",
        str(mp4_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print(f"Created: {mp4_path}")
        return mp4_path
    else:
        print(f"Conversion failed, using original")
        return mov_path


def extract_frames_from_video(video_path: Path, frames_dir: Path, 
                               max_frames: int = 0) -> Tuple[List[Path], int, float]:
    """
    Extract frames from video file to JPEG sequence.
    Returns (list of frame paths, total frame count in video, fps).
    """
    frames_dir.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video: {total_frames} frames at {fps:.1f} fps")
    
    frame_paths = []
    idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if max_frames > 0 and idx >= max_frames:
            break
        
        # Use 1-based indexing to match common conventions
        frame_path = frames_dir / f"frame_{idx+1:04d}.jpg"
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        frame_paths.append(frame_path)
        idx += 1
    
    cap.release()
    return frame_paths, total_frames, fps


def imread_rgb(path: str) -> Optional[np.ndarray]:
    """Read image as RGB numpy array."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def get_image_shape(frame_path: Path) -> Tuple[int, int]:
    """Get (height, width) of an image without loading full image."""
    img = cv2.imread(str(frame_path))
    if img is None:
        return (480, 640)  # fallback
    return img.shape[:2]


def get_center_point(h: int, w: int) -> np.ndarray:
    """Get center point coordinates."""
    return np.array([[w / 2, h / 2]], dtype=np.float32)


def get_center_box(h: int, w: int, ratio: float = 0.5) -> np.ndarray:
    """Get center box coordinates [x1, y1, x2, y2]."""
    margin_x = w * (1 - ratio) / 2
    margin_y = h * (1 - ratio) / 2
    return np.array([margin_x, margin_y, w - margin_x, h - margin_y], dtype=np.float32)


def keep_largest_cc(mask_u8: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component."""
    m = (mask_u8 > 0).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num <= 1:
        return (m * 255).astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + int(np.argmax(areas))
    m = (lbl == keep).astype(np.uint8)
    return (m * 255).astype(np.uint8)


def keep_center_component(mask_u8: np.ndarray) -> np.ndarray:
    """Keep the connected component closest to image center."""
    m = (mask_u8 > 0).astype(np.uint8)
    num, lbl, stats, centroids = cv2.connectedComponentsWithStats(m, 8)
    if num <= 1:
        return (m * 255).astype(np.uint8)
    
    h, w = mask_u8.shape
    center = np.array([w / 2, h / 2])
    
    # Find component whose centroid is closest to image center
    min_dist = float('inf')
    best_label = 1
    
    for i in range(1, num):
        dist = np.linalg.norm(centroids[i] - center)
        if dist < min_dist:
            min_dist = dist
            best_label = i
    
    m = (lbl == best_label).astype(np.uint8)
    return (m * 255).astype(np.uint8)


def clean_mask(mask_u8: np.ndarray, min_keep_area: int = 600, 
               max_hole_area: int = 5000, close_ksize: int = 3, 
               open_ksize: int = 0) -> np.ndarray:
    """Clean mask with morphological operations and hole filling."""
    m = (mask_u8 > 0).astype(np.uint8)
    
    # Morphological closing
    if close_ksize > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    
    # Remove small components, keep large ones
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + int(np.argmax(areas))
        keep = (lbl == largest)
        for i in range(1, num):
            if i != largest and stats[i, cv2.CC_STAT_AREA] >= min_keep_area:
                keep |= (lbl == i)
        m = keep.astype(np.uint8)
    
    # Fill small holes
    filled = ndimage.binary_fill_holes(m.astype(bool))
    holes = (filled & ~m.astype(bool)).astype(np.uint8)
    lbl_h, n_h = ndimage.label(holes)
    for i in range(1, n_h + 1):
        if np.sum(lbl_h == i) <= max_hole_area:
            m[lbl_h == i] = 1
    
    # Morphological opening
    if open_ksize > 0:
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k2, iterations=1)
    
    return (m * 255).astype(np.uint8)


def get_mask_filename(frame_path: Path, colmap_format: bool = False) -> str:
    """
    Get mask filename based on format preference.
    
    COLMAP format: frame_0001.jpg.png (appends .png to full image name)
    Default format: frame_0001_mask.png (adds _mask suffix)
    """
    if colmap_format:
        # COLMAP expects: {image_name}.png
        return f"{frame_path.name}.png"
    else:
        # Default: {stem}_mask.png
        return f"{frame_path.stem}_mask.png"


def create_video_from_frames(
    frames_dir: Path,
    output_path: Path,
    fps: float = 30.0,
    pattern: str = "frame_%04d.png",
    crf: int = 18,
    pix_fmt: str = "yuv420p"
) -> bool:
    """
    Create video from frame sequence using FFmpeg.
    """
    import re
    
    # Check if frames exist
    frame_files = sorted(frames_dir.glob("*.png"))
    if not frame_files:
        print(f"  No PNG frames found in {frames_dir}")
        return False
    
    # Detect pattern and start number from first file
    first_frame = frame_files[0].name
    
    # Try to find digits in the filename
    match = re.search(r'(\d+)', first_frame)
    if match:
        num = match.group(1)
        num_digits = len(num)
        start_number = int(num)
        start_pos = match.start()
        end_pos = match.end()
        prefix = first_frame[:start_pos]
        suffix = first_frame[end_pos:]
        pattern = f"{prefix}%0{num_digits}d{suffix}"
    else:
        print(f"  Could not detect frame numbering pattern in: {first_frame}")
        return False
    
    input_pattern = frames_dir / pattern
    print(f"  Using pattern: {pattern} (start: {start_number})")
    
    cmd = [
        "ffmpeg", "-y",  # Overwrite
        "-framerate", str(fps),
        "-start_number", str(start_number),
        "-i", str(input_pattern),
        "-c:v", "libx264",
        "-crf", str(crf),
        "-pix_fmt", pix_fmt,
        str(output_path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  Created: {output_path}")
            return True
        else:
            # Show more useful error
            stderr_lines = result.stderr.strip().split('\n')
            error_lines = [l for l in stderr_lines if 'error' in l.lower() or 'no such' in l.lower()]
            if error_lines:
                print(f"  FFmpeg error: {error_lines[-1]}")
            else:
                print(f"  FFmpeg failed (check pattern: {pattern})")
            return False
    except FileNotFoundError:
        print("  FFmpeg not found - please install FFmpeg")
        return False


def create_foreground_video(
    frames_dir: Path,
    output_path: Path,
    fps: float = 30.0,
    crf: int = 18
) -> bool:
    """
    Create foreground video from RGBA PNGs composited onto black background.
    """
    import re
    
    frame_files = sorted(frames_dir.glob("*.png"))
    if not frame_files:
        print(f"  No PNG frames found in {frames_dir}")
        return False
    
    # Detect pattern and start number from first file
    first_frame = frame_files[0].name
    
    # Try to find digits in the filename
    match = re.search(r'(\d+)', first_frame)
    if match:
        num = match.group(1)
        num_digits = len(num)
        start_number = int(num)
        start_pos = match.start()
        end_pos = match.end()
        prefix = first_frame[:start_pos]
        suffix = first_frame[end_pos:]
        pattern = f"{prefix}%0{num_digits}d{suffix}"
    else:
        print(f"  Could not detect frame numbering pattern in: {first_frame}")
        return False
    
    input_pattern = frames_dir / pattern
    print(f"  Using pattern: {pattern} (start: {start_number})")
    
    # Get frame dimensions from first frame
    first_img = cv2.imread(str(frame_files[0]), cv2.IMREAD_UNCHANGED)
    if first_img is None:
        print(f"  Could not read first frame")
        return False
    h, w = first_img.shape[:2]
    
    # MP4 with RGBA composited onto black background
    mp4_path = output_path.with_suffix('.mp4')
    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-start_number", str(start_number),
        "-i", str(input_pattern),
        "-filter_complex", f"color=black:s={w}x{h}[bg];[bg][0]overlay=shortest=1,format=yuv420p",
        "-c:v", "libx264",
        "-crf", str(crf),
        str(mp4_path)
    ]
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"  Created: {mp4_path}")
            return True
        else:
            stderr_lines = result.stderr.strip().split('\n')
            error_lines = [l for l in stderr_lines if 'error' in l.lower() or 'no such' in l.lower()]
            if error_lines:
                print(f"  FFmpeg error: {error_lines[-1]}")
            else:
                print(f"  FFmpeg failed")
            return False
    except FileNotFoundError:
        print("  FFmpeg not found")
        return False


def extract_mask_from_outputs(outputs: Dict[str, Any], h: int, w: int, debug: bool = False) -> np.ndarray:
    """
    Extract mask from SAM3 video predictor outputs.
    """
    if debug:
        print(f"  [DEBUG] Output keys: {list(outputs.keys())}")
        for k, v in outputs.items():
            if isinstance(v, torch.Tensor):
                print(f"    {k}: Tensor shape {v.shape}, dtype {v.dtype}", end="")
                if v.numel() > 0:
                    print(f", min={v.min().item():.3f}, max={v.max().item():.3f}")
                else:
                    print(" (EMPTY)")
            elif isinstance(v, np.ndarray):
                print(f"    {k}: ndarray shape {v.shape}, dtype {v.dtype}", end="")
                if v.size > 0:
                    print(f", min={v.min():.3f}, max={v.max():.3f}")
                else:
                    print(" (EMPTY)")
            elif isinstance(v, list):
                print(f"    {k}: list len {len(v)}")
            else:
                print(f"    {k}: {type(v).__name__}")
    
    # PRIMARY: Check for out_binary_masks (SAM3 native format)
    if "out_binary_masks" in outputs:
        binary_masks = outputs["out_binary_masks"]
        if isinstance(binary_masks, np.ndarray) and binary_masks.size > 0:
            if binary_masks.ndim == 3 and binary_masks.shape[0] > 0:
                mask = binary_masks[0].astype(np.uint8)
            elif binary_masks.ndim == 2:
                mask = binary_masks.astype(np.uint8)
            else:
                return np.zeros((h, w), dtype=np.uint8)
            
            if mask.shape == (w, h):
                mask = mask.T
            elif mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            
            return (mask * 255).astype(np.uint8)
        elif isinstance(binary_masks, torch.Tensor) and binary_masks.numel() > 0:
            if binary_masks.dim() == 3 and binary_masks.shape[0] > 0:
                mask = binary_masks[0].cpu().numpy().astype(np.uint8)
            elif binary_masks.dim() == 2:
                mask = binary_masks.cpu().numpy().astype(np.uint8)
            else:
                return np.zeros((h, w), dtype=np.uint8)
            
            if mask.shape == (w, h):
                mask = mask.T
            elif mask.shape != (h, w):
                mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            return (mask * 255).astype(np.uint8)
    
    # FALLBACK: Check for out_mask_logits
    if "out_mask_logits" in outputs:
        mask_logits = outputs["out_mask_logits"]
        if isinstance(mask_logits, torch.Tensor) and mask_logits.numel() > 0:
            if mask_logits.dim() == 4 and mask_logits.shape[0] > 0:
                mask = (mask_logits[0, 0] > 0).cpu().numpy()
            elif mask_logits.dim() == 3 and mask_logits.shape[0] > 0:
                mask = (mask_logits[0] > 0).cpu().numpy()
            elif mask_logits.dim() == 2:
                mask = (mask_logits > 0).cpu().numpy()
            else:
                return np.zeros((h, w), dtype=np.uint8)
            
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            return (mask * 255).astype(np.uint8)
    
    # FALLBACK: Check for 'masks' key
    if "masks" in outputs:
        masks = outputs["masks"]
        if isinstance(masks, torch.Tensor) and masks.numel() > 0:
            mask = (masks[0].squeeze() > 0).cpu().numpy()
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            return (mask * 255).astype(np.uint8)
        elif isinstance(masks, (list, np.ndarray)) and len(masks) > 0:
            first_mask = masks[0]
            if isinstance(first_mask, torch.Tensor):
                mask = (first_mask.squeeze() > 0).cpu().numpy()
            else:
                mask = np.array(first_mask).squeeze()
            if mask.shape != (h, w):
                mask = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            return (mask * 255).astype(np.uint8)
    
    return np.zeros((h, w), dtype=np.uint8)


# -------------- SAM3 Image Predictor ----------------
def process_with_image_predictor(frames: List[Path], args) -> List[np.ndarray]:
    """Process frames individually with SAM3 image predictor."""
    
    print("Loading SAM3 image model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model)
    
    from PIL import Image
    
    alpha_list = []
    prev_mask = None
    ref_h, ref_w = get_image_shape(frames[0])
    
    for idx, fpath in enumerate(tqdm(frames, desc="Processing frames")):
        rgb = imread_rgb(str(fpath))
        if rgb is None:
            print(f"[WARN] Could not read {fpath}")
            alpha_list.append(prev_mask if prev_mask is not None else np.zeros((ref_h, ref_w), dtype=np.uint8))
            continue
        
        h, w = rgb.shape[:2]
        pil_image = Image.fromarray(rgb)
        state = processor.set_image(pil_image)
        
        try:
            if args.use_center_point:
                center_box = get_center_box(h, w, args.center_box_ratio)
                output = processor.set_box_prompt(state=state, box=center_box.tolist())
            else:
                output = processor.set_text_prompt(state=state, prompt=args.prompt)
            
            masks = output.get("masks", [])
            scores = output.get("scores", [])
            
            if len(masks) > 0 and len(scores) > 0:
                valid_idx = [i for i, s in enumerate(scores) if s >= args.score_threshold]
                
                if valid_idx:
                    best_idx = valid_idx[0]
                    best_center_dist = float('inf')
                    center = np.array([w / 2, h / 2])
                    
                    for i in valid_idx:
                        mask = np.array(masks[i])
                        if mask.sum() > 0:
                            ys, xs = np.where(mask > 0)
                            centroid = np.array([xs.mean(), ys.mean()])
                            dist = np.linalg.norm(centroid - center)
                            if dist < best_center_dist:
                                best_center_dist = dist
                                best_idx = i
                    
                    m = (np.array(masks[best_idx]) * 255).astype(np.uint8)
                else:
                    m = np.zeros((h, w), dtype=np.uint8)
            else:
                m = np.zeros((h, w), dtype=np.uint8)
        
        except Exception as e:
            print(f"[WARN] Frame {idx} prediction failed: {e}")
            m = np.zeros((h, w), dtype=np.uint8)
        
        if m.sum() > 0:
            m = keep_center_component(m)
        
        m = clean_mask(m, args.min_keep_area, args.max_hole_area,
                       args.close_ksize, args.open_ksize)
        
        alpha_list.append(m)
        prev_mask = m
    
    return alpha_list


# -------------- SAM3 Video Predictor ----------------
def prepare_video_frames(frames: List[Path], output_dir: Path) -> Path:
    """Prepare frames as JPEG sequence for SAM3 video predictor."""
    video_dir = output_dir / "_sam3_video_tmp"
    video_dir.mkdir(exist_ok=True)
    
    for idx, src_frame in enumerate(frames):
        dst_name = f"{idx:05d}.jpg"
        dst_path = video_dir / dst_name
        img = cv2.imread(str(src_frame))
        if img is not None:
            cv2.imwrite(str(dst_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    
    return video_dir


def propagate_in_video(predictor, session_id: str) -> Dict[int, Dict]:
    """Propagate masks through video using streaming API."""
    outputs_per_frame = {}
    
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        frame_idx = response.get("frame_index")
        if frame_idx is not None:
            outputs_per_frame[frame_idx] = response.get("outputs", {})
    
    return outputs_per_frame


def process_with_video_predictor(frames: List[Path], args) -> List[np.ndarray]:
    """Process frames with SAM3 video predictor."""
    
    print("Loading SAM3 video predictor...")
    video_predictor = build_sam3_video_predictor()
    
    all_masks = []
    prev_mask = None
    ref_h, ref_w = get_image_shape(frames[0])
    
    chunk_size = args.chunk_size if args.chunk_size > 0 else len(frames)
    out_dir = Path(args.output_dir)
    
    for chunk_start in range(0, len(frames), chunk_size):
        chunk_end = min(chunk_start + chunk_size, len(frames))
        chunk_frames = frames[chunk_start:chunk_end]
        
        print(f"\n[Chunk {chunk_start}-{chunk_end}] Processing {len(chunk_frames)} frames...")
        
        video_dir = prepare_video_frames(chunk_frames, out_dir)
        
        first_rgb = imread_rgb(str(chunk_frames[0]))
        if first_rgb is not None:
            h, w = first_rgb.shape[:2]
        else:
            h, w = ref_h, ref_w
        
        session_id = None
        
        try:
            response = video_predictor.handle_request(
                request=dict(
                    type="start_session",
                    resource_path=str(video_dir),
                )
            )
            session_id = response["session_id"]
            print(f"  Session started: {session_id}")
            
            if args.use_center_point:
                center_pt = get_center_point(h, w)
                response = video_predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        points=center_pt.tolist(),
                        labels=[1],
                    )
                )
            else:
                response = video_predictor.handle_request(
                    request=dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        text=args.prompt,
                    )
                )
            
            initial_outputs = response.get("outputs", {})
            if initial_outputs:
                print(f"  Initial detection: found objects")
            else:
                print(f"  [WARN] No initial detection for prompt '{args.prompt}'")
            
            print(f"  Propagating through {len(chunk_frames)} frames...")
            video_segments = propagate_in_video(video_predictor, session_id)
            print(f"  Propagation complete: {len(video_segments)} frames with masks")
            
            for rel_idx in range(len(chunk_frames)):
                bgr = cv2.imread(str(chunk_frames[rel_idx]))
                if bgr is None:
                    all_masks.append(prev_mask if prev_mask is not None else np.zeros((h, w), dtype=np.uint8))
                    continue
                
                frame_h, frame_w = bgr.shape[:2]
                
                if rel_idx in video_segments:
                    frame_outputs = video_segments[rel_idx]
                    debug_this = (rel_idx == 0)
                    m = extract_mask_from_outputs(frame_outputs, frame_h, frame_w, debug=debug_this)
                else:
                    m = np.zeros((frame_h, frame_w), dtype=np.uint8)
                
                if m.sum() > 0:
                    m = keep_center_component(m)
                
                m = clean_mask(m, args.min_keep_area, args.max_hole_area,
                              args.close_ksize, args.open_ksize)
                
                all_masks.append(m)
                prev_mask = m
        
        except Exception as e:
            print(f"\n[ERROR] Chunk {chunk_start}-{chunk_end} failed: {e}")
            import traceback
            traceback.print_exc()
            
            for rel_idx in range(len(chunk_frames)):
                bgr = cv2.imread(str(chunk_frames[rel_idx]))
                if bgr is not None:
                    frame_h, frame_w = bgr.shape[:2]
                else:
                    frame_h, frame_w = h, w
                all_masks.append(prev_mask.copy() if prev_mask is not None else np.zeros((frame_h, frame_w), dtype=np.uint8))
        
        finally:
            if session_id is not None:
                try:
                    video_predictor.handle_request(
                        request=dict(
                            type="end_session",
                            session_id=session_id,
                        )
                    )
                except:
                    pass
            
            if video_dir.exists():
                shutil.rmtree(video_dir)
    
    return all_masks


# -------------- Main ----------------
def main():
    args = parse_args()
    
    in_path = Path(args.input).resolve()
    
    # Determine workflow based on input type
    if is_video_file(in_path):
        print(f"Input video: {in_path}")
        
        if in_path.suffix.lower() == '.mov':
            mp4_path = convert_mov_to_mp4(in_path)
        else:
            mp4_path = in_path
        
        base_name = in_path.stem
        if args.output_dir:
            out_dir = Path(args.output_dir).resolve()
        else:
            out_dir = in_path.parent / base_name
        
        out_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nExtracting frames to: {out_dir}/")
        frames, total_count, source_fps = extract_frames_from_video(mp4_path, out_dir, args.max_frames)
        print(f"Extracted {len(frames)} frames at {source_fps:.1f} fps")
        
        video_fps = args.video_fps if args.video_fps > 0 else source_fps
    
    else:
        print(f"Input directory: {in_path}")
        frames = load_frame_paths(in_path)
        print(f"Found {len(frames)} frames")
        
        if args.max_frames > 0:
            frames = frames[:args.max_frames]
            print(f"Limited to {len(frames)} frames for debugging")
        
        if args.output_dir:
            out_dir = Path(args.output_dir).resolve()
        else:
            out_dir = in_path
        
        base_name = in_path.name
        video_fps = args.video_fps if args.video_fps > 0 else 30.0
        source_fps = video_fps
    
    # Setup output subdirectories
    masks_dir = out_dir / "masks"
    fg_dir = out_dir / "foreground"
    video_out_dir = out_dir / "video"
    dbg_dir = out_dir / "debug"
    
    masks_dir.mkdir(exist_ok=True)
    fg_dir.mkdir(exist_ok=True)
    if args.save_video:
        video_out_dir.mkdir(exist_ok=True)
    if args.debug:
        dbg_dir.mkdir(exist_ok=True)
    
    # Report mask naming format
    if args.colmap_masks:
        print(f"Mask format: COLMAP (frame_0001.jpg.png)")
    else:
        print(f"Mask format: Default (frame_0001_mask.png)")
    
    print(f"Prompt: '{args.prompt}'" if not args.use_center_point else "Using center point prompt")
    
    # Process with appropriate predictor
    if args.force_image_mode:
        print("\nUsing SAM3 Image Predictor (per-frame)")
        masks = process_with_image_predictor(frames, args)
    else:
        print("\nUsing SAM3 Video Predictor")
        try:
            masks = process_with_video_predictor(frames, args)
        except Exception as e:
            print(f"\n[WARN] Video predictor failed: {e}")
            print("Falling back to image predictor...")
            masks = process_with_image_predictor(frames, args)
    
    # Save outputs
    print(f"\nSaving outputs...")
    info = []
    
    for idx, (fpath, alpha) in enumerate(tqdm(zip(frames, masks), total=len(frames), desc="Saving")):
        stem = fpath.stem
        bgr = cv2.imread(str(fpath))
        if bgr is None:
            continue
        
        h, w = bgr.shape[:2]
        
        if alpha.shape != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_NEAREST)
        
        # Save mask PNG with appropriate naming
        mask_filename = get_mask_filename(fpath, args.colmap_masks)
        cv2.imwrite(str(masks_dir / mask_filename), alpha)
        
        # Save foreground RGBA
        rgba = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        rgba[..., 3] = alpha
        cv2.imwrite(str(fg_dir / f"{stem}_fg.png"), rgba)
        
        # Debug visualization
        if args.debug and idx % 20 == 0:
            vis = bgr.copy()
            overlay = np.zeros_like(bgr)
            overlay[alpha > 0] = [0, 255, 0]
            vis = cv2.addWeighted(vis, 0.7, overlay, 0.3, 0)
            cv2.imwrite(str(dbg_dir / f"{stem}_debug.jpg"), vis)
        
        info.append({
            "frame": fpath.name,
            "mask": mask_filename,
            "index": idx,
            "mask_area": int(alpha.sum() // 255)
        })
    
    # Save metadata
    metadata = {
        "total_frames": len(frames),
        "source_fps": source_fps,
        "prompt": args.prompt if not args.use_center_point else "center_point",
        "use_center_point": args.use_center_point,
        "colmap_masks": args.colmap_masks,
        "chunk_size": args.chunk_size,
        "frames": info
    }
    
    with open(out_dir / "frame_info.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    # Summary
    total_area = sum(f["mask_area"] for f in info)
    avg_area = total_area / len(info) if info else 0
    
    print("\n✅ Processing complete!")
    print(f"   Frames processed:  {len(frames)}")
    print(f"   Average mask area: {avg_area:,.0f} pixels")
    print(f"\n   Output directory:  {out_dir}/")
    print(f"   ├── frames:        frame_*.jpg")
    print(f"   ├── masks/:        {masks_dir.name}/ ({'COLMAP format' if args.colmap_masks else 'default format'})")
    print(f"   ├── foreground/:   {fg_dir.name}/")
    
    # Create videos
    if args.save_video:
        print(f"\n📹 Creating videos at {video_fps:.1f} fps...")
        
        mask_video_path = video_out_dir / f"{base_name}_mask.mp4"
        create_video_from_frames(masks_dir, mask_video_path, fps=video_fps)
        
        fg_video_path = video_out_dir / f"{base_name}_foreground"
        create_foreground_video(fg_dir, fg_video_path, fps=video_fps)
        
        print(f"\n   └── video/:        {video_out_dir.name}/")
        print(f"       ├── {base_name}_mask.mp4")
        print(f"       └── {base_name}_foreground.mp4")
    
    if args.debug:
        print(f"   └── debug/:        {dbg_dir.name}/")
    
    print(f"\n🎉 Done!")


if __name__ == "__main__":
    main()