import numpy as np
from src.preprocessing.image_processor import ImagePreprocessor

def test_resize_and_pad():
    processor = ImagePreprocessor(target_size=(512, 512))
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    result = processor.resize_and_pad(img)
    assert result.shape == (512, 512, 3)
