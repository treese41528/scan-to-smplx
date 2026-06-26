"""
Mesh scaling and centering.
Scales meshes to real-world dimensions.
"""

from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import open3d as o3d

from .base import MeshProcessor, PipelineError
from .config import PipelineConfig


class MeshScaler(MeshProcessor):
    """
    Scales and centers mesh to real-world dimensions.
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize mesh scaler.
        
        Args:
            config: Pipeline configuration
        """
        super().__init__(config, name="MeshScaler")
    
    def execute(self, 
                input_path: Path,
                output_path: Path,
                target_height: Optional[float] = None) -> o3d.geometry.TriangleMesh:
        """
        Scale mesh to target height.
        
        Args:
            input_path: Path to input mesh
            output_path: Path to save scaled mesh
            target_height: Target height in meters (uses config if None)
            
        Returns:
            Scaled mesh
        """
        self.validate_input(input_path)
        
        target_height = target_height or self.config.target_height
        
        # Load mesh
        mesh = self.load_mesh(input_path)
        
        # Scale mesh
        mesh, scale_factor = self.scale_mesh(mesh, target_height)
        
        # Save result
        self.save_mesh(mesh, output_path)
        
        self.log_info(f"Applied scale factor: {scale_factor:.6f}")
        self.log_mesh_statistics(mesh, prefix="Scaled ")
        
        return mesh
    
    def validate_input(self, input_path: Path) -> None:
        """Validate input parameters."""
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input mesh not found: {input_path}")
    
    def scale_mesh(self,
                   mesh: o3d.geometry.TriangleMesh,
                   target_height: float) -> Tuple[o3d.geometry.TriangleMesh, float]:
        """
        Scale mesh to target height and center at origin.
        
        Args:
            mesh: Input mesh
            target_height: Target height in meters
            
        Returns:
            Tuple of (scaled mesh, scale factor)
            
        Raises:
            PipelineError: If mesh height is invalid
        """
        vertices = np.asarray(mesh.vertices).copy()
        
        # Determine up axis
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[self.config.up_axis]
        
        # Compute current height
        current_height = vertices[:, axis_idx].max() - vertices[:, axis_idx].min()
        
        if current_height <= 1e-6:
            raise PipelineError(
                f"Mesh height is near zero along {self.config.up_axis}-axis. "
                f"Check coordinate system or input mesh."
            )
        
        # Compute scale factor
        scale_factor = target_height / current_height
        
        self.log_info(f"Current height: {current_height:.4f}")
        self.log_info(f"Target height: {target_height:.4f}")
        self.log_info(f"Scale factor: {scale_factor:.6f}")
        
        # Apply scale
        vertices *= scale_factor
        
        # Center at origin
        center = vertices.mean(axis=0)
        vertices -= center
        
        self.log_info(f"Centered mesh at origin (offset: {center})")
        
        # Update mesh
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.compute_vertex_normals()
        
        return mesh, scale_factor