from fastapi import FastAPI, BackgroundTasks, HTTPException, status, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError
from sqlalchemy.orm import Session
from api_gateway.schemas import (
    InferenceRequest, InferenceResponse, BatchInferenceResponse,
    AsyncInferenceRequest, AsyncTaskResponse, TaskStatusResponse
)
from message_queue.redis_client import redis_queue
from task_manager.database import get_db, TaskStatus, TaskType
from task_manager.task_state_machine import TaskStateMachine
from monitoring.metrics import (
    task_submitted_total, task_completed_total, task_duration_seconds,
    task_progress, queue_size, retry_attempts_total, router as metrics_router
)
from notifications.webhook import webhook_notifier
from config.settings import settings
from config.logging_config import logger
import asyncio
import json
from datetime import datetime

app = FastAPI(
    title="7B Model Batch Inference API",
    description="FastAPI gateway for local 7B model batch inference with request buffering and async processing",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(metrics_router)

@app.on_event("startup")
async def startup():
    await redis_queue.connect()
    logger.info("API Gateway started successfully")

@app.on_event("shutdown")
async def shutdown():
    if redis_queue.client:
        await redis_queue.client.close()
    await webhook_notifier.close()
    logger.info("API Gateway shutdown completed")

def is_real_time_task(texts: list) -> bool:
    return len(texts) <= 8

@app.post("/api/v1/inference/batch", response_model=BatchInferenceResponse, status_code=status.HTTP_202_ACCEPTED)
async def batch_inference(request: InferenceRequest, background_tasks: BackgroundTasks):
    try:
        request_data = request.dict()
        request_id = await redis_queue.enqueue(request_data)
        current_queue_size = await redis_queue.get_queue_size()
        
        task_submitted_total.labels(task_type="real_time").inc()
        
        logger.info(f"Received real-time batch inference request: {request_id}, task_type: {request.task_type}, batch_size: {len(request.texts)}")
        
        return BatchInferenceResponse(
            request_id=request_id,
            status="pending",
            message="Request accepted and queued for real-time processing",
            queue_position=current_queue_size
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(e))
    except Exception as e:
        logger.error(f"Failed to process request: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

@app.post("/api/v1/inference/async", response_model=AsyncTaskResponse, status_code=status.HTTP_202_ACCEPTED)
async def async_inference(request: AsyncInferenceRequest, db: Session = Depends(get_db)):
    try:
        task_state_machine = TaskStateMachine(db)
        
        if task_state_machine.is_duplicate(request.user_id, request.dict()):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Duplicate request detected")
        
        task_data = request.dict(exclude={"user_id", "webhook_url"})
        task = task_state_machine.create_task(
            user_id=request.user_id,
            task_type=TaskType.ASYNC,
            task_data=task_data,
            webhook_url=request.webhook_url
        )
        
        task_submitted_total.labels(task_type="async").inc()
        
        message = json.dumps({
            "request_id": task.id,
            "data": task_data,
            "timestamp": datetime.utcnow().isoformat(),
            "task_type": "async"
        })
        await redis_queue.client.rpush(settings.REDIS_QUEUE_NAME, message)
        
        logger.info(f"Created async task: {task.id}, user_id: {request.user_id}, batch_size: {len(request.texts)}")
        
        estimated_time = f"{len(request.texts) * 2} seconds"
        return AsyncTaskResponse(
            task_id=task.id,
            status="submitted",
            message="Async task submitted successfully",
            estimated_time=estimated_time
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Failed to create async task: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

@app.get("/api/v1/inference/{request_id}", response_model=InferenceResponse)
async def get_inference_result(request_id: str):
    try:
        result = await redis_queue.get_result(request_id)
        if result is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Request not found")
        
        return InferenceResponse(
            request_id=request_id,
            status=result.get("status", "pending"),
            results=result.get("results"),
            error=result.get("error")
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Failed to get result for {request_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

@app.get("/api/v1/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(task_id: str, db: Session = Depends(get_db)):
    try:
        task_state_machine = TaskStateMachine(db)
        task = task_state_machine.get_task(task_id)
        
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
        
        return TaskStatusResponse(
            task_id=task.id,
            status=task.status.value,
            progress=task.progress,
            total_items=task.total_items,
            completed_items=task.completed_items,
            error_message=task.error_message,
            created_at=task.created_at.isoformat() if task.created_at else None,
            started_at=task.started_at.isoformat() if task.started_at else None,
            completed_at=task.completed_at.isoformat() if task.completed_at else None,
            retry_count=task.retry_count
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Failed to get task status for {task_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

@app.delete("/api/v1/tasks/{task_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_task(task_id: str, db: Session = Depends(get_db)):
    try:
        task_state_machine = TaskStateMachine(db)
        task = task_state_machine.get_task(task_id)
        
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Task not found")
        
        if task.status not in [TaskStatus.SUBMITTED, TaskStatus.RETRYING]:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot cancel a running or completed task")
        
        task_state_machine.delete_task(task_id)
        logger.info(f"Cancelled task: {task_id}")
    except HTTPException as e:
        raise e
    except Exception as e:
        logger.error(f"Failed to cancel task {task_id}: {e}")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Internal server error")

@app.get("/api/v1/health")
async def health_check():
    return {"status": "healthy", "service": "api-gateway"}

@app.get("/api/v1/queue/status")
async def get_queue_status():
    current_queue_size = await redis_queue.get_queue_size()
    queue_size.set(current_queue_size)
    return {
        "queue_name": settings.REDIS_QUEUE_NAME,
        "current_size": current_queue_size,
        "max_size": settings.MAX_QUEUE_SIZE,
        "message_expire_time": settings.MESSAGE_EXPIRE_TIME
    }