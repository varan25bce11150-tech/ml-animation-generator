from pathlib import Path
import imageio
import numpy as np
from loguru import logger

class VideoRenderer:
    def __init__(self, fps: int = 30, codec: str = "libx264"):
        self.fps = fps
        self.codec = codec

    def render_mp4(self, frames: list[np.ndarray], output_path: str | Path) -> Path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(out_path, fps=self.fps, codec=self.codec, quality=8)
        for frame in frames:
            writer.append_data(frame)
        writer.close()
        return out_path
