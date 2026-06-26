"""
Camera projection and transformation utilities.

Handles projection of 3D points to 2D images and coordinate system conversions.
"""

import numpy as np
from typing import Tuple, Optional

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class CameraProjector:
    """
    Camera projection utilities.

    Handles projection of 3D points to 2D image coordinates using
    camera intrinsics and extrinsics.
    """

    def __init__(
        self,
        K: np.ndarray,
        R: np.ndarray,
        t: np.ndarray,
        width: int,
        height: int,
        distortion: Optional[np.ndarray] = None
    ):
        """
        Initialize camera projector.

        Args:
            K: 3x3 intrinsic matrix
            R: 3x3 rotation matrix (world to camera)
            t: 3x1 translation vector (world to camera)
            width: Image width in pixels
            height: Image height in pixels
            distortion: Distortion coefficients (optional)
        """
        self.K = K
        self.R = R
        self.t = t
        self.width = width
        self.height = height
        self.distortion = distortion if distortion is not None else np.array([])

        # Compute projection matrix P = K[R|t]
        Rt = np.hstack([R, t.reshape(3, 1)])
        self.P = K @ Rt

        # Camera center in world coordinates
        self.C = -R.T @ t

    def project(
        self,
        points_3d: np.ndarray,
        check_bounds: bool = True,
        check_depth: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project 3D points to 2D image coordinates.

        Args:
            points_3d: (N, 3) array of 3D points in world coordinates
            check_bounds: If True, mark out-of-bounds points as invalid
            check_depth: If True, mark points behind camera as invalid

        Returns:
            uv: (N, 2) array of 2D pixel coordinates
            valid: (N,) boolean mask indicating valid projections
        """
        if points_3d.ndim == 1:
            points_3d = points_3d.reshape(1, -1)

        N = len(points_3d)

        # Transform to camera coordinates
        points_cam = (self.R @ points_3d.T).T + self.t

        # Check depth (points must be in front of camera)
        valid = np.ones(N, dtype=bool)
        if check_depth:
            valid &= points_cam[:, 2] > 0

        # Project to image plane
        if len(self.distortion) > 0 and HAS_CV2:
            # Use OpenCV for distortion
            uv, _ = cv2.projectPoints(
                points_3d.astype(np.float32),
                cv2.Rodrigues(self.R)[0],
                self.t.astype(np.float32),
                self.K.astype(np.float32),
                self.distortion.astype(np.float32)
            )
            uv = uv.reshape(-1, 2)
        else:
            # Simple pinhole projection (no distortion)
            if len(self.distortion) > 0 and not HAS_CV2:
                import warnings
                warnings.warn("OpenCV not available - ignoring distortion coefficients")
            points_cam_normalized = points_cam / points_cam[:, 2:3]
            uv = (self.K @ points_cam_normalized.T).T[:, :2]

        # Check bounds
        if check_bounds:
            valid &= (uv[:, 0] >= 0) & (uv[:, 0] < self.width)
            valid &= (uv[:, 1] >= 0) & (uv[:, 1] < self.height)

        return uv, valid

    def unproject(
        self,
        uv: np.ndarray,
        depth: np.ndarray
    ) -> np.ndarray:
        """
        Unproject 2D image points to 3D world coordinates.

        Args:
            uv: (N, 2) array of 2D pixel coordinates
            depth: (N,) array of depths

        Returns:
            points_3d: (N, 3) array of 3D points in world coordinates
        """
        if uv.ndim == 1:
            uv = uv.reshape(1, -1)
        if depth.ndim == 0:
            depth = np.array([depth])

        # Unproject to camera coordinates
        K_inv = np.linalg.inv(self.K)
        uv_hom = np.hstack([uv, np.ones((len(uv), 1))])
        points_cam = (K_inv @ uv_hom.T).T * depth[:, None]

        # Transform to world coordinates
        points_world = (self.R.T @ (points_cam - self.t).T).T

        return points_world

    def get_view_direction(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Get normalized view direction from camera to points.

        Args:
            points_3d: (N, 3) array of 3D points

        Returns:
            view_dirs: (N, 3) array of unit view directions
        """
        view_dirs = points_3d - self.C
        view_dirs /= np.linalg.norm(view_dirs, axis=1, keepdims=True)
        return view_dirs

    def get_viewing_angle(
        self,
        points_3d: np.ndarray,
        normals: np.ndarray
    ) -> np.ndarray:
        """
        Compute viewing angle between surface normal and view direction.

        Args:
            points_3d: (N, 3) array of 3D points
            normals: (N, 3) array of surface normals (unit vectors)

        Returns:
            angles: (N,) array of angles in degrees
        """
        view_dirs = self.get_view_direction(points_3d)

        # Compute dot product
        cos_angle = np.abs(np.sum(normals * view_dirs, axis=1))
        cos_angle = np.clip(cos_angle, -1, 1)

        angles = np.degrees(np.arccos(cos_angle))

        return angles

    def get_distance(self, points_3d: np.ndarray) -> np.ndarray:
        """
        Compute distance from camera center to points.

        Args:
            points_3d: (N, 3) array of 3D points

        Returns:
            distances: (N,) array of distances
        """
        return np.linalg.norm(points_3d - self.C, axis=1)


def sample_texture(
    image: np.ndarray,
    uv: np.ndarray,
    valid_mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Sample colors from image at given UV coordinates.

    Uses bilinear interpolation for sub-pixel accuracy.

    Args:
        image: (H, W, 3) image in RGB format (0-255 or 0-1)
        uv: (N, 2) array of pixel coordinates (u, v)
        valid_mask: (N,) boolean mask of valid points (optional)

    Returns:
        colors: (N, 3) array of RGB colors in [0, 1]
    """
    H, W = image.shape[:2]
    N = len(uv)

    # Initialize colors to black
    colors = np.zeros((N, 3))

    if valid_mask is None:
        valid_mask = np.ones(N, dtype=bool)

    # Filter valid points
    uv_valid = uv[valid_mask]

    if len(uv_valid) == 0:
        return colors

    # Use OpenCV remap for bilinear interpolation
    map_x = uv_valid[:, 0].astype(np.float32)
    map_y = uv_valid[:, 1].astype(np.float32)

    # Ensure image is float
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0

    # Sample colors (handle out of bounds gracefully)
    for i, (x, y) in enumerate(zip(map_x, map_y)):
        if 0 <= x < W-1 and 0 <= y < H-1:
            # Bilinear interpolation
            x0, y0 = int(x), int(y)
            x1, y1 = x0 + 1, y0 + 1

            dx = x - x0
            dy = y - y0

            c00 = image[y0, x0]
            c01 = image[y0, x1]
            c10 = image[y1, x0]
            c11 = image[y1, x1]

            color = (1-dx)*(1-dy)*c00 + dx*(1-dy)*c01 + (1-dx)*dy*c10 + dx*dy*c11

            colors[valid_mask][i] = color

    return colors


def create_camera_from_colmap(
    camera_colmap,
    image_colmap
) -> CameraProjector:
    """
    Create CameraProjector from COLMAP camera and image objects.

    Args:
        camera_colmap: COLMAP Camera object
        image_colmap: COLMAP Image object

    Returns:
        CameraProjector instance
    """
    return CameraProjector(
        K=camera_colmap.K,
        R=image_colmap.R,
        t=image_colmap.t,
        width=camera_colmap.width,
        height=camera_colmap.height,
        distortion=camera_colmap.distortion
    )
