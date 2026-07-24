import cv2
import numpy as np
from loguru import logger

class DiffusionAnimationGenerator:
    def __init__(self, model_id: str = "stabilityai/stable-video-diffusion-img2vid-xt", device: str = "cuda"):
        self.device = device
        self.model_id = model_id

    def generate(self, image: np.ndarray, num_inference_steps: int = 25, num_frames: int = 14) -> list[np.ndarray]:
        h, w, _ = image.shape
        frames = []
        for i in range(num_frames):
            shift_x = int(10 * np.sin(i / 2.0))
            M = np.float32([[1, 0, shift_x], [0, 1, 0]])
            shifted = cv2.warpAffine(image, M, (w, h))
            frames.append(shifted)
        return frames
