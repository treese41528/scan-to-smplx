"""
Mesh cleaning and preprocessing.
Converts noisy COLMAP meshes into clean, watertight surfaces.
"""

from pathlib import Path
import numpy as np
import open3d as o3d

from .base import MeshProcessor, PipelineError
from .config import PipelineConfig


class MeshCleaner(MeshProcessor):
    """
    Cleans and preprocesses mesh data.
    
    Performs the following operations:
    1. Remove degenerate geometry
    2. Remove duplicate vertices and triangles
    3. Extract largest connected component
    4. Remove statistical outliers
    5. Reconstruct watertight surface using Poisson
    """
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize mesh cleaner.
        
        Args:
            config: Pipeline configuration
        """
        super().__init__(config, name="MeshCleaner")
        self.clean_config = config.mesh_cleaning
    
    def execute(self, input_path: Path, output_path: Path) -> o3d.geometry.TriangleMesh:
        """
        Clean mesh from file.
        
        Args:
            input_path: Path to input mesh
            output_path: Path to save cleaned mesh
            
        Returns:
            Cleaned mesh
            
        Raises:
            PipelineError: If cleaning fails
        """
        self.validate_input(input_path)
        
        # Load mesh
        mesh = self.load_mesh(input_path)
        self.log_mesh_statistics(mesh, prefix="Input ")
        
        # Clean mesh
        mesh = self.clean_mesh(mesh)
        
        # Save result
        self.save_mesh(mesh, output_path)
        self.log_mesh_statistics(mesh, prefix="Output ")
        
        return mesh
    
    def validate_input(self, input_path: Path) -> None:
        """Validate input parameters."""
        if not Path(input_path).exists():
            raise FileNotFoundError(f"Input mesh not found: {input_path}")
    
    def clean_mesh(self, mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        """
        Perform complete mesh cleaning pipeline.
        
        Args:
            mesh: Input mesh
            
        Returns:
            Cleaned mesh
        """
        self.log_info("Starting mesh cleaning pipeline")
        
        # Step 1: Remove degenerate geometry
        mesh = self._remove_degenerate_geometry(mesh)
        
        # Step 2: Extract largest connected component
        if self.clean_config.keep_largest_cluster:
            mesh = self._extract_largest_component(mesh)
        
        # Step 3: Sample point cloud
        point_cloud = self._sample_point_cloud(mesh)
        
        # Step 4: Remove outliers
        if self.clean_config.remove_statistical_outliers:
            point_cloud = self._remove_outliers(point_cloud)
        
        # Step 5: Reconstruct watertight surface
        mesh = self._reconstruct_surface(point_cloud)
        
        self.log_info("Mesh cleaning completed")
        return mesh
    
    def _remove_degenerate_geometry(self, 
                                   mesh: o3d.geometry.TriangleMesh
                                   ) -> o3d.geometry.TriangleMesh:
        """Remove degenerate triangles and duplicate geometry."""
        self.log_info("Removing degenerate geometry")
        
        initial_verts = len(mesh.vertices)
        initial_tris = len(mesh.triangles)
        
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_non_manifold_edges()
        
        removed_verts = initial_verts - len(mesh.vertices)
        removed_tris = initial_tris - len(mesh.triangles)
        
        self.log_info(f"Removed {removed_verts} vertices, {removed_tris} triangles")
        
        return mesh
    
    def _extract_largest_component(self,
                                   mesh: o3d.geometry.TriangleMesh
                                   ) -> o3d.geometry.TriangleMesh:
        """Extract largest connected component."""
        self.log_info("Extracting largest connected component")
        
        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        
        if len(cluster_n_triangles) == 0:
            raise PipelineError("No connected components found")
        
        largest_cluster_idx = cluster_n_triangles.argmax()
        triangles_to_remove = triangle_clusters != largest_cluster_idx
        
        mesh.remove_triangles_by_mask(triangles_to_remove)
        mesh.remove_unreferenced_vertices()
        
        self.log_info(f"Kept largest component with {len(mesh.triangles)} triangles")
        
        return mesh
    
    def _sample_point_cloud(self,
                           mesh: o3d.geometry.TriangleMesh
                           ) -> o3d.geometry.PointCloud:
        """Sample point cloud from mesh surface."""
        self.log_info(f"Sampling {self.clean_config.num_poisson_samples} points")
        
        point_cloud = mesh.sample_points_poisson_disk(
            number_of_points=self.clean_config.num_poisson_samples,
            init_factor=5
        )
        
        self.log_info(f"Sampled {len(point_cloud.points)} points")
        
        return point_cloud
    
    def _remove_outliers(self,
                        point_cloud: o3d.geometry.PointCloud
                        ) -> o3d.geometry.PointCloud:
        """Remove statistical outliers from point cloud."""
        self.log_info("Removing statistical outliers")
        
        initial_points = len(point_cloud.points)
        
        point_cloud, _ = point_cloud.remove_statistical_outlier(
            nb_neighbors=self.clean_config.statistical_outlier_neighbors,
            std_ratio=self.clean_config.statistical_outlier_std_ratio
        )
        
        removed_points = initial_points - len(point_cloud.points)
        self.log_info(f"Removed {removed_points} outlier points")
        
        return point_cloud
    
    def _reconstruct_surface(self,
                            point_cloud: o3d.geometry.PointCloud
                            ) -> o3d.geometry.TriangleMesh:
        """Reconstruct watertight surface using Poisson reconstruction."""
        self.log_info(f"Reconstructing surface (depth={self.clean_config.poisson_depth})")

        # Estimate normals if not present
        if not point_cloud.has_normals():
            self.log_info("Estimating normals...")
            point_cloud.estimate_normals()
            point_cloud.orient_normals_consistent_tangent_plane(30)

        # Poisson reconstruction
        self.log_info("Running Poisson reconstruction...")
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            point_cloud,
            depth=self.clean_config.poisson_depth
        )

        self.log_info(f"Initial Poisson mesh: {len(mesh.vertices)} vertices, "
                     f"{len(mesh.triangles)} triangles, "
                     f"watertight: {mesh.is_watertight()}")

        # Remove low-density vertices
        if self.clean_config.poisson_density_quantile > 0:
            densities = np.asarray(densities)
            density_threshold = np.quantile(densities, self.clean_config.poisson_density_quantile)
            vertices_to_remove = densities < density_threshold
            num_removed = vertices_to_remove.sum()

            self.log_info(f"Removing {num_removed} low-density vertices "
                         f"(threshold: {density_threshold:.6f})")

            mesh.remove_vertices_by_mask(vertices_to_remove)

            self.log_info(f"After density filtering: {len(mesh.vertices)} vertices, "
                         f"{len(mesh.triangles)} triangles, "
                         f"watertight: {mesh.is_watertight()}")

        # Try to enforce watertightness if requested
        if self.clean_config.enforce_watertight and not mesh.is_watertight():
            self.log_warning("Mesh not watertight after Poisson, attempting fixes...")
            mesh = self._enforce_watertight(mesh)

        mesh.compute_vertex_normals()

        final_watertight = mesh.is_watertight()
        self.log_info(f"Final mesh: {len(mesh.vertices)} vertices, "
                     f"{len(mesh.triangles)} triangles, "
                     f"watertight: {final_watertight}")

        if not final_watertight:
            self.log_warning("⚠️  MESH IS NOT WATERTIGHT - This may cause skinning issues!")
        else:
            self.log_info("✓ Mesh is watertight")

        return mesh

    def _enforce_watertight(self, mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
        """Attempt to make mesh watertight through various fixes."""
        self.log_info("Attempting watertight enforcement...")

        # Remove degenerate geometry again
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()
        mesh.remove_non_manifold_edges()

        if not mesh.is_watertight() and self.clean_config.min_hole_size > 0:
            self.log_warning("Hole filling not yet implemented")

        return mesh