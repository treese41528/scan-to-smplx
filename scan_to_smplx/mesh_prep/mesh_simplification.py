"""
Mesh simplification and decimation.
Reduces mesh complexity while preserving shape quality.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import open3d as o3d

from .base import MeshProcessor, PipelineError
from .config import PipelineConfig


class MeshSimplifier(MeshProcessor):
    """
    Simplifies meshes using quadric decimation.
    
    Reduces vertex count while preserving:
    - Overall shape
    - Important features
    - Vertex colors (if present)
    - Surface normals
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize mesh simplifier.
        
        Args:
            config: Pipeline configuration
        """
        super().__init__(config, name="MeshSimplifier")
    
    def execute(
        self,
        input_path: Path,
        output_path: Path,
        target_vertices: Optional[int] = None,
        reduction_ratio: Optional[float] = None
    ) -> o3d.geometry.TriangleMesh:
        """
        Simplify mesh to target vertex count or reduction ratio.
        
        Args:
            input_path: Path to input mesh
            output_path: Path to save simplified mesh
            target_vertices: Target number of vertices (takes priority)
            reduction_ratio: Reduction ratio 0-1 (e.g., 0.1 = keep 10%)
            
        Returns:
            Simplified mesh
            
        Raises:
            PipelineError: If simplification fails
            ValueError: If neither target nor ratio specified
        """
        self.validate_input(input_path)
        
        # Load mesh
        mesh = self.load_mesh(input_path)
        initial_verts = len(mesh.vertices)
        
        self.log_mesh_statistics(mesh, prefix="Input ")
        
        # Determine target vertex count
        if target_vertices is not None:
            target = target_vertices
        elif reduction_ratio is not None:
            target = int(initial_verts * reduction_ratio)
        else:
            raise ValueError("Must specify either target_vertices or reduction_ratio")
        
        # Simplify
        mesh_simplified = self.simplify_mesh(mesh, target)
        
        # Save result
        self.save_mesh(mesh_simplified, output_path)
        
        final_verts = len(mesh_simplified.vertices)
        reduction_pct = 100 * (1 - final_verts / initial_verts)
        
        self.log_info(f"Simplified: {initial_verts:,} → {final_verts:,} vertices "
                     f"({reduction_pct:.1f}% reduction)")
        self.log_mesh_statistics(mesh_simplified, prefix="Output ")
        
        return mesh_simplified
    
    def validate_input(self, input_path: Path) -> None:
        """Validate input parameters."""
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input mesh not found: {input_path}")
    
    def simplify_mesh(
        self,
        mesh: o3d.geometry.TriangleMesh,
        target_vertices: int,
        preserve_boundary: bool = True
    ) -> o3d.geometry.TriangleMesh:
        """
        Simplify mesh using quadric error decimation.
        
        Args:
            mesh: Input mesh
            target_vertices: Target number of vertices
            preserve_boundary: Preserve boundary edges
            
        Returns:
            Simplified mesh
            
        Raises:
            PipelineError: If simplification fails
        """
        initial_verts = len(mesh.vertices)
        
        if target_vertices >= initial_verts:
            self.log_warning(f"Target {target_vertices:,} >= current {initial_verts:,}, "
                           f"returning original mesh")
            return mesh
        
        self.log_info(f"Simplifying: {initial_verts:,} → {target_vertices:,} vertices")
        
        # Preserve colors if present
        has_colors = mesh.has_vertex_colors()
        if has_colors:
            colors = np.asarray(mesh.vertex_colors).copy()
            self.log_info("Preserving vertex colors during simplification")
        
        # Quadric decimation
        try:
            mesh_simplified = mesh.simplify_quadric_decimation(
                target_number_of_triangles=target_vertices * 2  # Rough heuristic
            )
            
            # If not enough reduction, try again with direct vertex target
            if len(mesh_simplified.vertices) > target_vertices * 1.2:
                self.log_info("Applying additional simplification...")
                mesh_simplified = mesh.simplify_vertex_clustering(
                    voxel_size=self._compute_voxel_size(mesh, target_vertices)
                )
            
        except Exception as e:
            raise PipelineError(f"Simplification failed: {e}")
        
        final_verts = len(mesh_simplified.vertices)
        
        # Transfer colors if needed
        if has_colors:
            mesh_simplified = self._transfer_colors(mesh, mesh_simplified, colors)
        
        # Recompute normals
        mesh_simplified.compute_vertex_normals()
        
        self.log_info(f"Simplified to {final_verts:,} vertices")
        
        return mesh_simplified
    
    def _compute_voxel_size(
        self,
        mesh: o3d.geometry.TriangleMesh,
        target_vertices: int
    ) -> float:
        """
        Compute voxel size for vertex clustering.
        
        Args:
            mesh: Input mesh
            target_vertices: Target vertex count
            
        Returns:
            Voxel size
        """
        vertices = np.asarray(mesh.vertices)
        bbox_size = vertices.max(axis=0) - vertices.min(axis=0)
        volume = np.prod(bbox_size)
        
        # Estimate voxel size from target density
        current_verts = len(vertices)
        ratio = target_vertices / current_verts
        voxel_size = (volume / target_vertices) ** (1/3)
        
        return voxel_size
    
    def _transfer_colors(
        self,
        mesh_source: o3d.geometry.TriangleMesh,
        mesh_target: o3d.geometry.TriangleMesh,
        source_colors: np.ndarray
    ) -> o3d.geometry.TriangleMesh:
        """
        Transfer colors from source to simplified mesh.
        
        Args:
            mesh_source: Original mesh
            mesh_target: Simplified mesh
            source_colors: Original vertex colors
            
        Returns:
            Target mesh with transferred colors
        """
        from scipy.spatial import cKDTree
        
        source_verts = np.asarray(mesh_source.vertices)
        target_verts = np.asarray(mesh_target.vertices)
        
        # Find nearest source vertex for each target vertex
        tree = cKDTree(source_verts)
        _, indices = tree.query(target_verts, k=1)
        
        # Transfer colors
        target_colors = source_colors[indices]
        mesh_target.vertex_colors = o3d.utility.Vector3dVector(target_colors)
        
        self.log_info("Transferred vertex colors to simplified mesh")
        
        return mesh_target
    
    def simplify_for_smplx_fitting(
        self,
        mesh: o3d.geometry.TriangleMesh,
        max_vertices: int = 50000
    ) -> o3d.geometry.TriangleMesh:
        """
        Simplify mesh specifically for SMPL-X fitting.
        
        Uses conservative settings to preserve shape quality while
        reducing memory requirements.
        
        Args:
            mesh: Input mesh
            max_vertices: Maximum vertices for fitting (default: 50k)
            
        Returns:
            Simplified mesh suitable for SMPL-X fitting
        """
        current_verts = len(mesh.vertices)
        
        if current_verts <= max_vertices:
            self.log_info(f"Mesh has {current_verts:,} vertices, "
                         f"no simplification needed (max: {max_vertices:,})")
            return mesh
        
        self.log_info(f"Simplifying for SMPL-X fitting: "
                     f"{current_verts:,} → {max_vertices:,} vertices")
        
        return self.simplify_mesh(mesh, max_vertices)


def simplify_mesh_file(
    input_path: Path,
    output_path: Path,
    target_vertices: int,
    config: Optional[PipelineConfig] = None
) -> o3d.geometry.TriangleMesh:
    """
    Convenience function to simplify a mesh file.
    
    Args:
        input_path: Path to input mesh
        output_path: Path to save simplified mesh
        target_vertices: Target number of vertices
        config: Pipeline configuration (uses default if None)
        
    Returns:
        Simplified mesh
    """
    if config is None:
        config = PipelineConfig()
    
    simplifier = MeshSimplifier(config)
    return simplifier.execute(input_path, output_path, target_vertices=target_vertices)