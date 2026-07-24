from pydantic import BaseModel

class HealthResponse(BaseModel):
    status: str
    version: str
    cuda_available: bool
