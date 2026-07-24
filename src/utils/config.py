from pathlib import Path
from typing import Any
import yaml
from loguru import logger

def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded configuration from {path}")
    return config
