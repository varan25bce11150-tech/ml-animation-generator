import cv2
import numpy as np
from loguru import logger

class RIFEInterpolatorAdapter:
    def __init__(self, device: str = "cuda"):
        self.device = device

    def interpolate(self, frame1: np.ndarray, frame2: np.ndarray, factor: int = 2) -> list[np.ndarray]:
        num_intermediate = factor - 1
        interpolated = [frame1]
        for i in range(1, num_intermediate + 1):
            alpha = i / (num_intermediate + 1)
            blend = cv2.addWeighted(frame1, 1 - alpha, frame2, alpha, 0)
            interpolated.append(blend)
        interpolated.append(frame2)
        return interpolated
