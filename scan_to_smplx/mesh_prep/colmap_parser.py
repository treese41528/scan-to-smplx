"""
COLMAP reconstruction parser.

Reads COLMAP binary and text formats for cameras, images, and points3D.
Supports both sparse and dense reconstructions.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import struct
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Camera:
    """COLMAP camera model with intrinsics."""

    # Camera model types
    CAMERA_MODELS = {
        0: "SIMPLE_PINHOLE",
        1: "PINHOLE",
        2: "SIMPLE_RADIAL",
        3: "RADIAL",
        4: "OPENCV",
        5: "OPENCV_FISHEYE",
        6: "FULL_OPENCV",
        7: "FOV",
        8: "SIMPLE_RADIAL_FISHEYE",
        9: "RADIAL_FISHEYE",
        10: "THIN_PRISM_FISHEYE"
    }

    def __init__(
        self,
        camera_id: int,
        model: str,
        width: int,
        height: int,
        params: np.ndarray
    ):
        """
        Initialize camera.

        Args:
            camera_id: Unique camera ID
            model: Camera model name (e.g., "PINHOLE", "OPENCV")
            width: Image width in pixels
            height: Image height in pixels
            params: Camera parameters (fx, fy, cx, cy, distortion coefficients)
        """
        self.id = camera_id
        self.model = model
        self.width = width
        self.height = height
        self.params = params

    @property
    def K(self) -> np.ndarray:
        """
        Get 3x3 intrinsic matrix.

        Returns:
            Intrinsic matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        """
        if self.model == "SIMPLE_PINHOLE":
            f, cx, cy = self.params[:3]
            fx = fy = f
        elif self.model == "PINHOLE":
            fx, fy, cx, cy = self.params[:4]
        elif self.model in ["SIMPLE_RADIAL", "RADIAL", "OPENCV"]:
            fx, fy, cx, cy = self.params[:4]
        else:
            fx, fy, cx, cy = self.params[:4]

        return np.array([
            [fx, 0, cx],
            [0, fy, cy],
            [0, 0, 1]
        ])

    @property
    def distortion(self) -> np.ndarray:
        """Get distortion coefficients (if any)."""
        if self.model == "SIMPLE_PINHOLE" or self.model == "PINHOLE":
            return np.array([])
        elif self.model == "SIMPLE_RADIAL":
            return self.params[4:5]  # k1
        elif self.model == "RADIAL":
            return self.params[4:6]  # k1, k2
        elif self.model == "OPENCV":
            return self.params[4:8]  # k1, k2, p1, p2
        else:
            return self.params[4:]


class Image:
    """COLMAP image with camera pose."""

    def __init__(
        self,
        image_id: int,
        qvec: np.ndarray,
        tvec: np.ndarray,
        camera_id: int,
        name: str,
        xys: Optional[np.ndarray] = None,
        point3D_ids: Optional[np.ndarray] = None
    ):
        """
        Initialize image.

        Args:
            image_id: Unique image ID
            qvec: Quaternion rotation (qw, qx, qy, qz) - world to camera
            tvec: Translation vector (tx, ty, tz) - world to camera
            camera_id: Associated camera ID
            name: Image filename
            xys: 2D keypoints (N, 2)
            point3D_ids: Associated 3D point IDs (N,)
        """
        self.id = image_id
        self.qvec = qvec
        self.tvec = tvec
        self.camera_id = camera_id
        self.name = name
        self.xys = xys if xys is not None else np.array([])
        self.point3D_ids = point3D_ids if point3D_ids is not None else np.array([])

    @property
    def R(self) -> np.ndarray:
        """
        Get rotation matrix (world to camera).

        Returns:
            3x3 rotation matrix
        """
        return qvec2rotmat(self.qvec)

    @property
    def t(self) -> np.ndarray:
        """
        Get translation vector (world to camera).

        Returns:
            3x1 translation vector
        """
        return self.tvec

    @property
    def camera_center(self) -> np.ndarray:
        """
        Get camera center in world coordinates.

        Returns:
            3D position of camera center
        """
        return -self.R.T @ self.tvec


class Point3D:
    """COLMAP 3D point."""

    def __init__(
        self,
        point3D_id: int,
        xyz: np.ndarray,
        rgb: np.ndarray,
        error: float,
        image_ids: np.ndarray,
        point2D_idxs: np.ndarray
    ):
        """
        Initialize 3D point.

        Args:
            point3D_id: Unique point ID
            xyz: 3D position (x, y, z)
            rgb: RGB color (r, g, b) in [0, 255]
            error: Reprojection error
            image_ids: IDs of images observing this point
            point2D_idxs: Indices of 2D observations in each image
        """
        self.id = point3D_id
        self.xyz = xyz
        self.rgb = rgb
        self.error = error
        self.image_ids = image_ids
        self.point2D_idxs = point2D_idxs


class COLMAPReconstruction:
    """
    Load and parse COLMAP reconstruction.

    Supports both binary and text formats.
    """

    def __init__(
        self,
        reconstruction_path: Union[str, Path],
        format: str = "binary"
    ):
        """
        Load COLMAP reconstruction.

        Args:
            reconstruction_path: Path to sparse/0 or dense/0 directory
            format: "binary" or "text"
        """
        self.path = Path(reconstruction_path)
        self.format = format

        if not self.path.exists():
            raise FileNotFoundError(f"Reconstruction path not found: {self.path}")

        logger.info(f"Loading COLMAP reconstruction from {self.path}")

        # Load cameras, images, and points
        self.cameras = self._read_cameras()
        self.images = self._read_images()
        self.points3D = self._read_points3D()

        logger.info(f"Loaded {len(self.cameras)} cameras, {len(self.images)} images, "
                   f"{len(self.points3D)} 3D points")

    def _read_cameras(self) -> Dict[int, Camera]:
        """Read cameras.bin or cameras.txt."""
        if self.format == "binary":
            return self._read_cameras_binary()
        else:
            return self._read_cameras_text()

    def _read_cameras_binary(self) -> Dict[int, Camera]:
        """Read cameras from cameras.bin."""
        cameras = {}
        camera_file = self.path / "cameras.bin"

        if not camera_file.exists():
            logger.warning(f"cameras.bin not found at {camera_file}")
            return cameras

        with open(camera_file, "rb") as f:
            num_cameras = struct.unpack("<Q", f.read(8))[0]

            for _ in range(num_cameras):
                camera_id = struct.unpack("<I", f.read(4))[0]
                model_id = struct.unpack("<i", f.read(4))[0]
                width = struct.unpack("<Q", f.read(8))[0]
                height = struct.unpack("<Q", f.read(8))[0]

                model_name = Camera.CAMERA_MODELS.get(model_id, "UNKNOWN")

                # Read parameters (number depends on model)
                num_params = self._get_num_params(model_id)
                params = struct.unpack(f"<{num_params}d", f.read(8 * num_params))
                params = np.array(params)

                cameras[camera_id] = Camera(camera_id, model_name, width, height, params)

        return cameras

    def _read_cameras_text(self) -> Dict[int, Camera]:
        """Read cameras from cameras.txt."""
        cameras = {}
        camera_file = self.path / "cameras.txt"

        if not camera_file.exists():
            logger.warning(f"cameras.txt not found at {camera_file}")
            return cameras

        with open(camera_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                camera_id = int(parts[0])
                model_name = parts[1]
                width = int(parts[2])
                height = int(parts[3])
                params = np.array([float(p) for p in parts[4:]])

                cameras[camera_id] = Camera(camera_id, model_name, width, height, params)

        return cameras

    def _read_images(self) -> Dict[int, Image]:
        """Read images.bin or images.txt."""
        if self.format == "binary":
            return self._read_images_binary()
        else:
            return self._read_images_text()

    def _read_images_binary(self) -> Dict[int, Image]:
        """Read images from images.bin."""
        images = {}
        image_file = self.path / "images.bin"

        if not image_file.exists():
            logger.warning(f"images.bin not found at {image_file}")
            return images

        with open(image_file, "rb") as f:
            num_images = struct.unpack("<Q", f.read(8))[0]

            for _ in range(num_images):
                image_id = struct.unpack("<I", f.read(4))[0]
                qvec = struct.unpack("<4d", f.read(32))
                tvec = struct.unpack("<3d", f.read(24))
                camera_id = struct.unpack("<I", f.read(4))[0]

                # Read image name (null-terminated string)
                name = b""
                while True:
                    char = f.read(1)
                    if char == b"\x00":
                        break
                    name += char
                name = name.decode("utf-8")

                # Read 2D points
                num_points2D = struct.unpack("<Q", f.read(8))[0]
                xys = np.zeros((num_points2D, 2))
                point3D_ids = np.zeros(num_points2D, dtype=int)

                for i in range(num_points2D):
                    x, y = struct.unpack("<2d", f.read(16))
                    point3D_id = struct.unpack("<Q", f.read(8))[0]
                    xys[i] = [x, y]
                    point3D_ids[i] = point3D_id

                images[image_id] = Image(
                    image_id,
                    np.array(qvec),
                    np.array(tvec),
                    camera_id,
                    name,
                    xys,
                    point3D_ids
                )

        return images

    def _read_images_text(self) -> Dict[int, Image]:
        """Read images from images.txt."""
        images = {}
        image_file = self.path / "images.txt"

        if not image_file.exists():
            logger.warning(f"images.txt not found at {image_file}")
            return images

        with open(image_file, "r") as f:
            lines = f.readlines()

            i = 0
            while i < len(lines):
                line = lines[i].strip()
                if not line or line.startswith("#"):
                    i += 1
                    continue

                # First line: IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
                parts = line.split()
                image_id = int(parts[0])
                qvec = np.array([float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])])
                tvec = np.array([float(parts[5]), float(parts[6]), float(parts[7])])
                camera_id = int(parts[8])
                name = parts[9]

                # Second line: POINTS2D (x, y, point3D_id triplets)
                i += 1
                if i < len(lines):
                    points_line = lines[i].strip()
                    if points_line and not points_line.startswith("#"):
                        points_parts = points_line.split()
                        num_points = len(points_parts) // 3
                        xys = np.zeros((num_points, 2))
                        point3D_ids = np.zeros(num_points, dtype=int)

                        for j in range(num_points):
                            xys[j] = [float(points_parts[3*j]), float(points_parts[3*j+1])]
                            point3D_ids[j] = int(points_parts[3*j+2])
                    else:
                        xys = np.array([])
                        point3D_ids = np.array([])
                else:
                    xys = np.array([])
                    point3D_ids = np.array([])

                images[image_id] = Image(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
                i += 1

        return images

    def _read_points3D(self) -> Dict[int, Point3D]:
        """Read points3D.bin or points3D.txt."""
        if self.format == "binary":
            return self._read_points3D_binary()
        else:
            return self._read_points3D_text()

    def _read_points3D_binary(self) -> Dict[int, Point3D]:
        """Read 3D points from points3D.bin."""
        points3D = {}
        points_file = self.path / "points3D.bin"

        if not points_file.exists():
            logger.warning(f"points3D.bin not found at {points_file}")
            return points3D

        with open(points_file, "rb") as f:
            num_points = struct.unpack("<Q", f.read(8))[0]

            for _ in range(num_points):
                point3D_id = struct.unpack("<Q", f.read(8))[0]
                xyz = struct.unpack("<3d", f.read(24))
                rgb = struct.unpack("<3B", f.read(3))
                error = struct.unpack("<d", f.read(8))[0]

                track_length = struct.unpack("<Q", f.read(8))[0]
                track_elems = struct.unpack(f"<{2*track_length}I", f.read(8 * track_length))

                image_ids = np.array(track_elems[0::2])
                point2D_idxs = np.array(track_elems[1::2])

                points3D[point3D_id] = Point3D(
                    point3D_id,
                    np.array(xyz),
                    np.array(rgb),
                    error,
                    image_ids,
                    point2D_idxs
                )

        return points3D

    def _read_points3D_text(self) -> Dict[int, Point3D]:
        """Read 3D points from points3D.txt."""
        points3D = {}
        points_file = self.path / "points3D.txt"

        if not points_file.exists():
            logger.warning(f"points3D.txt not found at {points_file}")
            return points3D

        with open(points_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue

                parts = line.split()
                point3D_id = int(parts[0])
                xyz = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                rgb = np.array([int(parts[4]), int(parts[5]), int(parts[6])])
                error = float(parts[7])

                # Track: image_id, point2D_idx pairs
                track = parts[8:]
                image_ids = np.array([int(track[i]) for i in range(0, len(track), 2)])
                point2D_idxs = np.array([int(track[i]) for i in range(1, len(track), 2)])

                points3D[point3D_id] = Point3D(
                    point3D_id, xyz, rgb, error, image_ids, point2D_idxs
                )

        return points3D

    def get_camera(self, image_id: int) -> Tuple[Camera, Image]:
        """
        Get camera and image for given image ID.

        Args:
            image_id: Image ID

        Returns:
            Tuple of (Camera, Image)
        """
        if image_id not in self.images:
            raise KeyError(f"Image ID {image_id} not found")

        image = self.images[image_id]
        camera = self.cameras[image.camera_id]

        return camera, image

    def get_point_cloud(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get sparse point cloud.

        Returns:
            Tuple of (points, colors) where points is (N, 3) and colors is (N, 3) in [0, 1]
        """
        if not self.points3D:
            return np.array([]), np.array([])

        points = np.array([p.xyz for p in self.points3D.values()])
        colors = np.array([p.rgb for p in self.points3D.values()]) / 255.0

        return points, colors

    @staticmethod
    def _get_num_params(model_id: int) -> int:
        """Get number of parameters for camera model."""
        # SIMPLE_PINHOLE: f, cx, cy
        # PINHOLE: fx, fy, cx, cy
        # SIMPLE_RADIAL: f, cx, cy, k1
        # RADIAL: f, cx, cy, k1, k2
        # OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
        params_per_model = {
            0: 3,   # SIMPLE_PINHOLE
            1: 4,   # PINHOLE
            2: 4,   # SIMPLE_RADIAL
            3: 5,   # RADIAL
            4: 8,   # OPENCV
            5: 8,   # OPENCV_FISHEYE
            6: 12,  # FULL_OPENCV
            7: 5,   # FOV
            8: 4,   # SIMPLE_RADIAL_FISHEYE
            9: 5,   # RADIAL_FISHEYE
            10: 12  # THIN_PRISM_FISHEYE
        }
        return params_per_model.get(model_id, 4)


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.

    Args:
        qvec: Quaternion (qw, qx, qy, qz)

    Returns:
        3x3 rotation matrix
    """
    qw, qx, qy, qz = qvec

    R = np.array([
        [1 - 2*qy**2 - 2*qz**2, 2*qx*qy - 2*qz*qw, 2*qx*qz + 2*qy*qw],
        [2*qx*qy + 2*qz*qw, 1 - 2*qx**2 - 2*qz**2, 2*qy*qz - 2*qx*qw],
        [2*qx*qz - 2*qy*qw, 2*qy*qz + 2*qx*qw, 1 - 2*qx**2 - 2*qy**2]
    ])

    return R


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """
    Convert rotation matrix to quaternion.

    Args:
        R: 3x3 rotation matrix

    Returns:
        Quaternion (qw, qx, qy, qz)
    """
    trace = np.trace(R)

    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (R[2, 1] - R[1, 2]) * s
        qy = (R[0, 2] - R[2, 0]) * s
        qz = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    return np.array([qw, qx, qy, qz])
