from typing import Tuple
import cv2
import numpy as np
from loguru import logger

class ImagePreprocessor:
    def __init__(self, target_size: Tuple[int, int] = (512, 512), padding_mode: str = "reflect"):
        self.target_size = target_size
        self.padding_mode = cv2.BORDER_REFLECT if padding_mode == "reflect" else cv2.BORDER_CONSTANT

    def resize_and_pad(self, image: np.ndarray) -> np.ndarray:
        target_w, target_h = self.target_size
        h, w = image.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        top = (target_h - new_h) // 2
        bottom = target_h - new_h - top
        left = (target_w - new_w) // 2
        right = target_w - new_w - left
        return cv2.copyMakeBorder(resized, top, bottom, left, right, self.padding_mode, value=[0, 0, 0])
