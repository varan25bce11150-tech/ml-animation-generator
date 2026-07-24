from pathlib import Path
import numpy as np
from loguru import logger
from src.preprocessing.image_processor import ImagePreprocessor
from src.diffusion.generator import DiffusionAnimationGenerator
from src.frame_interpolation.interpolator import RIFEInterpolatorAdapter
from src.style_transfer.stylizer import StyleTransferEngine
from src.rendering.renderer import VideoRenderer

class AnimationPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.preprocessor = ImagePreprocessor(target_size=tuple(config["preprocessing"]["target_size"]))
        self.diffusion_gen = DiffusionAnimationGenerator(model_id=config["diffusion"]["model_id"])
        self.interpolator = RIFEInterpolatorAdapter()
        self.stylizer = StyleTransferEngine(style_type="anime")
        self.renderer = VideoRenderer(fps=config["rendering"]["fps"])

    def run(self, image: np.ndarray, apply_style: bool = True, output_filename: str = "output.mp4") -> Path:
        processed_img = self.preprocessor.resize_and_pad(image)
        raw_frames = self.diffusion_gen.generate(processed_img, num_frames=14)
        smooth_frames = []
        for i in range(len(raw_frames) - 1):
            interpolated = self.interpolator.interpolate(raw_frames[i], raw_frames[i + 1], factor=2)
            smooth_frames.extend(interpolated[:-1])
        smooth_frames.append(raw_frames[-1])
        if apply_style:
            smooth_frames = [self.stylizer.apply_style(f) for f in smooth_frames]
        output_path = Path(self.config["paths"]["output_dir"]) / output_filename
        return self.renderer.render_mp4(smooth_frames, output_path)
