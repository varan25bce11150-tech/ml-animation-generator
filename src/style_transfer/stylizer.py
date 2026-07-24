import cv2
import numpy as np

class StyleTransferEngine:
    def __init__(self, style_type: str = "anime"):
        self.style_type = style_type

    def apply_style(self, frame: np.ndarray) -> np.ndarray:
        if self.style_type == "anime":
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            gray_blur = cv2.medianBlur(gray, 5)
            edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
            color = cv2.bilateralFilter(frame, 9, 300, 300)
            return cv2.bitwise_and(color, color, mask=edges)
        return frame
