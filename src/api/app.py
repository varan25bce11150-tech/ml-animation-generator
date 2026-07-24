import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from src.api.schemas import HealthResponse
from src.pipeline.animation_pipeline import AnimationPipeline
from src.utils.config import load_config

app = FastAPI(title="ML Animation Generator API")
config = load_config("configs/default_config.yaml")
pipeline = AnimationPipeline(config)

@app.get("/")
async def root():
    return {"message": "Welcome to ML Animation Generator API! Visit /docs for API documentation."}

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(status="healthy", version="1.0.0", cuda_available=torch.cuda.is_available())

@app.post("/animate")
async def animate_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        output_path = pipeline.run(image_rgb, output_filename="api_output.mp4")
        return FileResponse(output_path, media_type="video/mp4", filename="animation.mp4")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
