import torch
from loguru import logger

def get_optimal_device(requested_device: str = "cuda") -> torch.device:
    if requested_device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name^(0^)}")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device.")
    return device
