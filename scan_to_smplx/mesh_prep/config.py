"""
Configuration dataclasses for the mesh pipeline.

Centralizes parameters and paths used by the released stages (mesh cleaning,
scaling, COLMAP integration, and basic SMPL fitting). Some nested config groups
(e.g. skinning/texture/optimization) describe parameters for the broader pipeline
whose implementations are not part of this open release; they are kept here only so
that configuration files round-trip cleanly and contain no algorithms themselves.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Literal
import logging
import json

# Location of the classic SMPL body model files used by SMPLConfig below. These are
# NOT distributed with this project (they are licensed separately by the Max Planck
# Institute -- see CREDITS.md). This expects the directory that directly contains the
# SMPL_{GENDER}.pkl files (e.g. ".../models/smpl"). Override via SMPL_DIR.
#
# NOTE: this is distinct from SMPL_MODEL_PATH used by examples/fit_smplx_basic.py,
# which is the *parent* models/ directory (the smplx loader appends "smplx/" itself).
DEFAULT_SMPL_MODEL_PATH = Path(os.environ.get("SMPL_DIR", "models/smpl"))


@dataclass
class SMPLConfig:
    """Configuration for SMPL model."""

    model_path: Path = field(default_factory=lambda: DEFAULT_SMPL_MODEL_PATH)
    gender: Literal["neutral", "male", "female"] = "neutral"
    num_betas: int = 10
    num_body_joints: int = 23  # Excluding root
    
    def __post_init__(self):
        """Validate configuration."""
        self.model_path = Path(self.model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"SMPL model path not found: {self.model_path}")
        
        expected_file = self.model_path / f"SMPL_{self.gender.upper()}.pkl"
        if not expected_file.exists():
            raise FileNotFoundError(f"SMPL model file not found: {expected_file}")


@dataclass
class MeshCleaningConfig:
    """Configuration for mesh cleaning operations."""

    num_poisson_samples: int = 300000
    statistical_outlier_neighbors: int = 20
    statistical_outlier_std_ratio: float = 2.0
    poisson_depth: int = 9
    poisson_density_quantile: float = 0.001  # How much low-density to remove (0-1)
    remove_statistical_outliers: bool = True
    keep_largest_cluster: bool = True
    enforce_watertight: bool = True  # Try to ensure watertightness
    min_hole_size: int = 100  # Fill holes smaller than this

    def __post_init__(self):
        """Validate configuration."""
        if self.num_poisson_samples < 1000:
            raise ValueError("num_poisson_samples must be >= 1000")
        if self.poisson_depth < 5 or self.poisson_depth > 12:
            logging.warning(f"Unusual poisson_depth: {self.poisson_depth}. Typical range: 5-12")
        if not 0 <= self.poisson_density_quantile <= 1:
            raise ValueError("poisson_density_quantile must be between 0 and 1")


@dataclass
class AlignmentConfig:
    """Configuration for ICP alignment."""
    
    icp_threshold: float = 0.05
    icp_max_iterations: int = 100
    voxel_size: float = 0.005
    num_scan_samples: int = 200000
    estimation_method: Literal["point_to_point", "point_to_plane"] = "point_to_plane"
    
    def __post_init__(self):
        """Validate configuration."""
        if self.icp_threshold <= 0:
            raise ValueError("icp_threshold must be positive")
        if self.voxel_size <= 0:
            raise ValueError("voxel_size must be positive")


@dataclass
class SkinningConfig:
    """Configuration for skinning weight transfer."""
    
    num_nearest_neighbors: int = 1
    use_barycentric: bool = False  # Future enhancement
    normalize_weights: bool = True
    weight_clamp_min: float = 0.0
    weight_epsilon: float = 1e-8
    
    def __post_init__(self):
        """Validate configuration."""
        if self.num_nearest_neighbors < 1:
            raise ValueError("num_nearest_neighbors must be >= 1")


@dataclass
class COLMAPConfig:
    """Configuration for COLMAP reconstruction."""

    reconstruction_path: Path
    image_dir: Path
    format: Literal["binary", "text"] = "binary"
    model_type: Literal["sparse", "dense"] = "sparse"

    # Coordinate system
    coordinate_system: Literal["colmap", "opengl", "opencv"] = "colmap"

    # Frame selection
    use_all_frames: bool = True
    frame_indices: Optional[list[int]] = None
    frame_stride: int = 1  # Use every Nth frame

    def __post_init__(self):
        """Validate configuration."""
        self.reconstruction_path = Path(self.reconstruction_path)
        self.image_dir = Path(self.image_dir)

        if not self.reconstruction_path.exists():
            raise FileNotFoundError(f"COLMAP reconstruction not found: {self.reconstruction_path}")

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")


@dataclass
class TextureConfig:
    """Configuration for texture transfer."""

    # Method
    method: Literal["vertex_color", "uv_texture"] = "vertex_color"
    texture_size: int = 2048  # For UV textures

    # Multi-view fusion
    multiview_fusion: Literal["weighted_mean", "median", "max_weight"] = "weighted_mean"

    # Confidence weights
    w_angle: float = 1.0       # Viewing angle weight
    w_distance: float = 0.5    # Distance weight
    w_visibility: float = 2.0  # Visibility weight

    # Temporal filtering
    temporal_filter: Literal["gaussian", "median", "bilateral", "none"] = "gaussian"
    temporal_window: int = 5
    temporal_sigma: Optional[float] = None  # Auto-computed if None

    # Visibility checking
    check_occlusion: bool = True
    occlusion_method: Literal["simple", "raycasting", "zbuffer"] = "simple"
    depth_tolerance: float = 0.01  # meters

    # View selection
    angle_threshold: float = 85.0  # degrees
    min_distance: Optional[float] = None  # meters
    max_distance: Optional[float] = None  # meters

    # Fallback color
    fallback_color: tuple[float, float, float] = (0.7, 0.7, 0.7)

    def __post_init__(self):
        """Validate configuration."""
        if self.texture_size < 256 or self.texture_size > 8192:
            raise ValueError(f"texture_size must be in [256, 8192], got {self.texture_size}")

        if self.temporal_sigma is None:
            self.temporal_sigma = self.temporal_window / 3.0


@dataclass
class OptimizationConfig:
    """Configuration for SMPL parameter optimization."""

    # Enable/disable optimization
    enable_shape_optimization: bool = False
    enable_pose_optimization: bool = False

    # Optimization parameters
    max_iterations: int = 500
    learning_rate: float = 1e-3
    convergence_threshold: float = 1e-4

    # Loss weights
    w_mesh: float = 1.0
    w_silhouette: float = 0.5
    w_joints_2d: float = 0.1
    w_reg_shape: float = 0.01
    w_reg_pose: float = 0.001
    w_temporal: float = 0.1

    # Temporal smoothness
    use_temporal_prior: bool = True
    temporal_window: int = 3

    # Shape optimization
    optimize_shape_frames: int = 10


@dataclass
class PipelineConfig:
    """
    Main pipeline configuration.
    
    Includes all settings for SMPL retargeting, COLMAP integration,
    texture transfer, and optimization.
    """
    
    # Core configurations
    smpl: SMPLConfig = field(default_factory=SMPLConfig)
    mesh_cleaning: MeshCleaningConfig = field(default_factory=MeshCleaningConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    skinning: SkinningConfig = field(default_factory=SkinningConfig)
    
    # Extended configurations (optional)
    colmap: Optional[COLMAPConfig] = None
    texture: TextureConfig = field(default_factory=TextureConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)
    
    # Global settings
    target_height: float = 1.72
    up_axis: Literal["x", "y", "z"] = "y"
    device: str = "cuda"
    verbose: bool = True
    
    # Paths
    workspace: Optional[Path] = None
    output_dir: Optional[Path] = None
    
    def __post_init__(self):
        """Validate and setup configuration."""
        if self.target_height <= 0:
            raise ValueError("target_height must be positive")
        
        # Convert paths
        if self.workspace:
            self.workspace = Path(self.workspace)
        if self.output_dir:
            self.output_dir = Path(self.output_dir)
        
        # Setup logging
        if self.verbose:
            logging.basicConfig(
                level=logging.INFO,
                format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
        else:
            logging.basicConfig(level=logging.WARNING)
    
    @classmethod
    def from_colmap(
        cls,
        reconstruction_path: Path,
        image_dir: Path,
        **kwargs
    ) -> 'PipelineConfig':
        """
        Create configuration for COLMAP-based pipeline.

        Args:
            reconstruction_path: Path to COLMAP sparse/dense reconstruction
            image_dir: Path to images
            **kwargs: Additional configuration parameters

        Returns:
            PipelineConfig instance
        """
        colmap_config = COLMAPConfig(
            reconstruction_path=reconstruction_path,
            image_dir=image_dir
        )
        return cls(colmap=colmap_config, **kwargs)
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'PipelineConfig':
        """Create configuration from dictionary."""
        smpl_config = SMPLConfig(**config_dict.get('smpl', {}))
        mesh_config = MeshCleaningConfig(**config_dict.get('mesh_cleaning', {}))
        align_config = AlignmentConfig(**config_dict.get('alignment', {}))
        skin_config = SkinningConfig(**config_dict.get('skinning', {}))
        
        colmap_config = None
        if 'colmap' in config_dict and config_dict['colmap'] is not None:
            colmap_config = COLMAPConfig(**config_dict['colmap'])
        
        texture_config = TextureConfig(**config_dict.get('texture', {}))
        opt_config = OptimizationConfig(**config_dict.get('optimization', {}))
        
        return cls(
            smpl=smpl_config,
            mesh_cleaning=mesh_config,
            alignment=align_config,
            skinning=skin_config,
            colmap=colmap_config,
            texture=texture_config,
            optimization=opt_config,
            **{k: v for k, v in config_dict.items() 
               if k not in ['smpl', 'mesh_cleaning', 'alignment', 'skinning', 
                           'colmap', 'texture', 'optimization']}
        )
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        def convert_paths(obj):
            """Recursively convert Path objects to strings."""
            if isinstance(obj, Path):
                return str(obj)
            elif isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_paths(item) for item in obj]
            return obj
        
        return {
            'smpl': convert_paths(self.smpl.__dict__),
            'mesh_cleaning': convert_paths(self.mesh_cleaning.__dict__),
            'alignment': convert_paths(self.alignment.__dict__),
            'skinning': convert_paths(self.skinning.__dict__),
            'colmap': convert_paths(self.colmap.__dict__) if self.colmap else None,
            'texture': convert_paths(self.texture.__dict__),
            'optimization': convert_paths(self.optimization.__dict__),
            'target_height': self.target_height,
            'up_axis': self.up_axis,
            'device': self.device,
            'verbose': self.verbose,
            'workspace': str(self.workspace) if self.workspace else None,
            'output_dir': str(self.output_dir) if self.output_dir else None,
        }
    
    def save(self, filepath: Path):
        """Save configuration to JSON file."""
        filepath = Path(filepath)
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        if self.verbose:
            logging.info(f"Saved configuration to {filepath}")
    
    @classmethod
    def load(cls, filepath: Path) -> 'PipelineConfig':
        """Load configuration from JSON file."""
        filepath = Path(filepath)
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


# Preset configurations
def get_default_config() -> PipelineConfig:
    """Get default configuration."""
    return PipelineConfig()


def get_fast_config() -> PipelineConfig:
    """Get configuration optimized for speed."""
    config = PipelineConfig()
    
    # Fast mesh cleaning
    config.mesh_cleaning.num_poisson_samples = 100000
    config.mesh_cleaning.poisson_depth = 8
    config.mesh_cleaning.remove_statistical_outliers = False
    config.mesh_cleaning.enforce_watertight = False
    
    # Fast alignment
    config.alignment.num_scan_samples = 50000
    config.alignment.icp_max_iterations = 50
    
    # Fast texture
    config.texture.check_occlusion = False
    config.texture.temporal_filter = "none"
    config.texture.multiview_fusion = "max_weight"
    
    # No optimization
    config.optimization.enable_shape_optimization = False
    config.optimization.enable_pose_optimization = False
    
    return config


def get_quality_config() -> PipelineConfig:
    """Get configuration optimized for quality."""
    config = PipelineConfig()
    
    # High-quality mesh cleaning
    config.mesh_cleaning.num_poisson_samples = 500000
    config.mesh_cleaning.poisson_depth = 10
    config.mesh_cleaning.remove_statistical_outliers = True
    config.mesh_cleaning.enforce_watertight = True
    
    # Precise alignment
    config.alignment.num_scan_samples = 300000
    config.alignment.icp_max_iterations = 200
    config.alignment.voxel_size = 0.002
    
    # High-quality texture
    config.texture.check_occlusion = True
    config.texture.occlusion_method = "zbuffer"
    config.texture.temporal_filter = "bilateral"
    config.texture.multiview_fusion = "weighted_mean"
    config.texture.temporal_window = 7
    
    # Enable optimization
    config.optimization.enable_shape_optimization = True
    config.optimization.max_iterations = 1000
    
    return config