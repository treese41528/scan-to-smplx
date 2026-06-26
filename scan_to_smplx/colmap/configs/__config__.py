"""
COLMAP Configuration Files

Contains YAML/JSON configuration templates for reconstruction.
"""

from pathlib import Path

CONFIG_DIR = Path(__file__).parent

def get_default_config_path() -> Path:
    """Return path to default colmap_config.yaml"""
    return CONFIG_DIR / "colmap_config.yaml"