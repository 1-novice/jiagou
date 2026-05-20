from pydantic import BaseModel, field_validator
from typing import List, Optional, Literal
from config.settings import settings

class InferenceRequest(BaseModel):
    texts: List[str]
    task_type: Literal["text_classification", "information_extraction", "code_explanation", "general"] = "general"
    max_length: Optional[int] = 512
    temperature: Optional[float] = 0.7

    @field_validator('texts')
    def validate_texts(cls, v):
        if not v or len(v) == 0:
            raise ValueError("texts list cannot be empty")
        if len(v) > settings.MAX_BATCH_REQUESTS:
            raise ValueError(f"batch size exceeds maximum {settings.MAX_BATCH_REQUESTS}")
        for text in v:
            if len(text.strip()) == 0:
                raise ValueError("text cannot be empty")
            if len(text) > settings.MAX_TEXT_LENGTH:
                raise ValueError(f"text length exceeds maximum {settings.MAX_TEXT_LENGTH} characters")
        return v

    @field_validator('max_length')
    def validate_max_length(cls, v):
        if v and v > 4096:
            raise ValueError("max_length cannot exceed 4096")
        return v

    @field_validator('temperature')
    def validate_temperature(cls, v):
        if v and (v < 0 or v > 2):
            raise ValueError("temperature must be between 0 and 2")
        return v

class InferenceResponse(BaseModel):
    request_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    results: Optional[List[str]] = None
    error: Optional[str] = None
    queue_position: Optional[int] = None

class BatchInferenceResponse(BaseModel):
    request_id: str
    status: Literal["pending", "processing", "completed", "failed"]
    message: str
    queue_position: Optional[int] = None

class AsyncInferenceRequest(BaseModel):
    texts: List[str]
    task_type: Literal["text_classification", "information_extraction", "code_explanation", "general"] = "general"
    max_length: Optional[int] = 512
    temperature: Optional[float] = 0.7
    user_id: Optional[str] = "default_user"
    webhook_url: Optional[str] = None

    @field_validator('texts')
    def validate_texts(cls, v):
        if not v or len(v) == 0:
            raise ValueError("texts list cannot be empty")
        for text in v:
            if len(text.strip()) == 0:
                raise ValueError("text cannot be empty")
            if len(text) > settings.MAX_TEXT_LENGTH:
                raise ValueError(f"text length exceeds maximum {settings.MAX_TEXT_LENGTH} characters")
        return v

    @field_validator('max_length')
    def validate_max_length(cls, v):
        if v and v > 4096:
            raise ValueError("max_length cannot exceed 4096")
        return v

    @field_validator('temperature')
    def validate_temperature(cls, v):
        if v and (v < 0 or v > 2):
            raise ValueError("temperature must be between 0 and 2")
        return v

class AsyncTaskResponse(BaseModel):
    task_id: str
    status: Literal["submitted", "processing", "completed", "failed", "retrying"]
    message: str
    estimated_time: Optional[str] = None

class TaskStatusResponse(BaseModel):
    task_id: str
    status: Literal["submitted", "processing", "completed", "failed", "retrying"]
    progress: float
    total_items: int
    completed_items: int
    error_message: Optional[str] = None
    created_at: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    retry_count: int = 0