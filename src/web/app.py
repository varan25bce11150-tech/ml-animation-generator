import gradio as gr
import numpy as np
from src.pipeline.animation_pipeline import AnimationPipeline
from src.utils.config import load_config

config = load_config("configs/default_config.yaml")
pipeline = AnimationPipeline(config)

def process_animation(input_image: np.ndarray, fps: int) -> str:
    if input_image is None:
        raise gr.Error("Please upload an image!")
    pipeline.config["rendering"]["fps"] = fps
    output_path = pipeline.run(input_image, output_filename="web_output.mp4")
    return str(output_path)

def create_ui():
    with gr.Blocks(title="ML Animation Generator") as demo:
        gr.Markdown("# ?? ML-Powered Animation Generator")
        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="numpy", label="Input Image")
                fps_slider = gr.Slider(minimum=15, maximum=60, value=30, step=1, label="FPS")
                generate_btn = gr.Button("Generate Animation", variant="primary")
            with gr.Column():
                video_output = gr.Video(label="Rendered Output")
        generate_btn.click(fn=process_animation, inputs=[image_input, fps_slider], outputs=[video_output])
    return demo

if __name__ == "__main__":
    ui = create_ui()
    ui.launch(server_name="0.0.0.0", server_port=7860)
