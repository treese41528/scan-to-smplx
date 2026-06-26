"""
Browser-based 3D viewers.

- view_joint_ply.py: Flask server that auto-discovers and serves PLY files from a
  COLMAP workspace (sparse + dense), rendered with Three.js. Run it directly:
      python -m scan_to_smplx.viewers.view_joint_ply --workspace path/to/workspace

- ply_sequence_viewer.html: standalone (no server) Three.js viewer for a single
  PLY or a folder of frame_*.ply files. Open it in a browser.
"""
