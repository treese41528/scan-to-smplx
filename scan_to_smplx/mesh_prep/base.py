"""
Base classes for pipeline components.
Provides common interfaces and utilities.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Dict
import logging
import open3d as o3d
import numpy as np

from .config import PipelineConfig


class PipelineStep(ABC):
    """Abstract base class for pipeline steps."""
    
    def __init__(self, config: PipelineConfig, name: Optional[str] = None):
        """
        Initialize pipeline step.
        
        Args:
            config: Pipeline configuration
            name: Optional name for this step (defaults to class name)
        """
        self.config = config
        self.name = name or self.__class__.__name__
        self.logger = logging.getLogger(self.name)
    
    @abstractmethod
    def execute(self, *args, **kwargs) -> Any:
        """
        Execute this pipeline step.
        
        Returns:
            Result of the pipeline step
        """
        pass
    
    def validate_input(self, *args, **kwargs) -> None:
        """
        Validate input parameters.
        Override in subclasses for specific validation.
        """
        pass
    
    def log_info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(f"[{self.name}] {message}")
    
    def log_warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(f"[{self.name}] {message}")
    
    def log_error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(f"[{self.name}] {message}")


class MeshProcessor(PipelineStep):
    """Base class for mesh processing operations."""
    
    def load_mesh(self, path: Path) -> o3d.geometry.TriangleMesh:
        """
        Load triangle mesh from file.
        
        Args:
            path: Path to mesh file
            
        Returns:
            Loaded mesh
            
        Raises:
            FileNotFoundError: If mesh file doesn't exist
            RuntimeError: If mesh loading fails
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Mesh file not found: {path}")
        
        self.log_info(f"Loading mesh from {path}")
        mesh = o3d.io.read_triangle_mesh(str(path))
        
        if not mesh.has_vertices():
            raise RuntimeError(f"Failed to load valid mesh from {path}")
        
        self.log_info(f"Loaded mesh: {len(mesh.vertices)} vertices, "
                     f"{len(mesh.triangles)} triangles")
        return mesh
    
    def save_mesh(self, mesh: o3d.geometry.TriangleMesh, path: Path) -> None:
        """
        Save triangle mesh to file.
        
        Args:
            mesh: Mesh to save
            path: Output path
            
        Raises:
            RuntimeError: If saving fails
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        self.log_info(f"Saving mesh to {path}")
        success = o3d.io.write_triangle_mesh(str(path), mesh)
        
        if not success:
            raise RuntimeError(f"Failed to save mesh to {path}")
        
        self.log_info(f"Successfully saved mesh ({len(mesh.vertices)} vertices)")
    
    def compute_mesh_statistics(self, mesh: o3d.geometry.TriangleMesh) -> Dict[str, Any]:
        """
        Compute mesh statistics.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Dictionary of statistics
        """
        vertices = np.asarray(mesh.vertices)
        
        stats = {
            'num_vertices': len(vertices),
            'num_triangles': len(mesh.triangles),
            'bounds_min': vertices.min(axis=0),
            'bounds_max': vertices.max(axis=0),
            'center': vertices.mean(axis=0),
            'is_watertight': mesh.is_watertight(),
            'is_vertex_manifold': mesh.is_vertex_manifold(),
            'is_edge_manifold': mesh.is_edge_manifold(),
        }
        
        # Compute height along up axis
        axis_idx = {'x': 0, 'y': 1, 'z': 2}[self.config.up_axis]
        stats['height'] = vertices[:, axis_idx].max() - vertices[:, axis_idx].min()
        
        return stats
    
    def log_mesh_statistics(self, mesh: o3d.geometry.TriangleMesh, 
                           prefix: str = "") -> None:
        """Log mesh statistics."""
        stats = self.compute_mesh_statistics(mesh)
        
        self.log_info(f"{prefix}Mesh statistics:")
        self.log_info(f"  Vertices: {stats['num_vertices']}")
        self.log_info(f"  Triangles: {stats['num_triangles']}")
        self.log_info(f"  Height ({self.config.up_axis}-axis): {stats['height']:.4f}")
        self.log_info(f"  Bounds: [{stats['bounds_min']}, {stats['bounds_max']}]")
        self.log_info(f"  Watertight: {stats['is_watertight']}")
        self.log_info(f"  Manifold: {stats['is_vertex_manifold']}")


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


class PipelineError(Exception):
    """Raised when pipeline execution fails."""
    pass