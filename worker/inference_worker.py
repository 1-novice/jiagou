import asyncio
import psutil
import json
from datetime import datetime
from message_queue.redis_client import redis_queue
from task_manager.database import SessionLocal, Task, TaskStatus, TaskType
from task_manager.task_state_machine import TaskStateMachine
from notifications.webhook import webhook_notifier
from semantic_cache.cache_manager import semantic_cache_manager
from routing.model_router import model_router
from monitoring.metrics import (
    task_completed_total, task_duration_seconds, task_progress,
    retry_attempts_total, queue_size,
    cache_hit_total, cache_miss_total
)
from config.settings import settings
from config.logging_config import logger

class InferenceWorker:
    def __init__(self, worker_id: int):
        self.worker_id = worker_id
        self.running = False
        self.pause_event = asyncio.Event()
        self.pause_event.set()
        self.db = SessionLocal()

    def check_system_resources(self) -> bool:
        cpu_usage = psutil.cpu_percent()
        memory_usage = psutil.virtual_memory().percent
        
        if cpu_usage > 90:
            logger.warning(f"CPU usage {cpu_usage}% too high, pausing worker")
            return False
        if memory_usage > 90:
            logger.warning(f"Memory usage {memory_usage}% too high, pausing worker")
            return False
        return True

    async def process_async_task(self, message: dict) -> bool:
        request_id = message["request_id"]
        request_data = message["data"]
        
        task_state_machine = TaskStateMachine(self.db)
        task = task_state_machine.get_task(request_id)
        
        if not task:
            logger.error(f"Task {request_id} not found in database")
            return False
        
        start_time = datetime.now()
        
        try:
            task_state_machine.update_status(request_id, TaskStatus.PROCESSING)
            
            texts = request_data["texts"]
            task_type = request_data.get("task_type", "general")
            max_length = request_data.get("max_length", 512)
            temperature = request_data.get("temperature", 0.7)
            
            logger.info(f"Worker {self.worker_id} processing async task {request_id}, task_type: {task_type}, batch_size: {len(texts)}")
            
            cached_results, cache_hit = semantic_cache_manager.check_cache(texts, task_type)
            
            if cache_hit:
                cache_hit_total.inc()
                results = cached_results
                logger.info(f"Cache hit for task {request_id}")
            else:
                cache_miss_total.inc()
                
                results = model_router.route_and_generate(texts, task_type, max_length, temperature)
                
                semantic_cache_manager.store_in_cache(texts, results, task_type)
            
            batch_size = settings.BATCH_SIZE
            for i in range(0, len(texts), batch_size):
                completed_items = min(i + batch_size, len(texts))
                task_state_machine.update_progress(request_id, completed_items)
                task_progress.labels(task_id=request_id).set((completed_items / len(texts)) * 100)
            
            task_state_machine.update_status(request_id, TaskStatus.COMPLETED)
            
            await redis_queue.set_result(request_id, {
                "status": "completed",
                "results": results,
                "task_type": task_type,
                "cache_hit": cache_hit
            })
            
            duration = (datetime.now() - start_time).total_seconds()
            task_duration_seconds.labels(task_type="async").observe(duration)
            task_completed_total.labels(task_type="async", status="completed").inc()
            
            if task.webhook_url:
                await webhook_notifier.send_notification(
                    webhook_url=task.webhook_url,
                    task_id=request_id,
                    status="completed",
                    result_url=f"/api/v1/inference/{request_id}"
                )
            
            logger.info(f"Worker {self.worker_id} completed async task {request_id} in {duration:.2f}s")
            return True
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Worker {self.worker_id} failed to process async task {request_id}: {error_msg}")
            
            task_state_machine.update_status(request_id, TaskStatus.FAILED, error_message=error_msg)
            await redis_queue.set_result(request_id, {
                "status": "failed",
                "error": error_msg
            })
            
            if task_state_machine.schedule_retry(request_id):
                retry_attempts_total.labels(task_id=request_id).inc()
                logger.info(f"Scheduled retry {task.retry_count} for task {request_id}")
            else:
                task_completed_total.labels(task_type="async", status="failed").inc()
                
                if task.webhook_url:
                    await webhook_notifier.send_notification(
                        webhook_url=task.webhook_url,
                        task_id=request_id,
                        status="failed",
                        error_message=error_msg
                    )
            
            return False

    async def process_real_time_request(self, message: dict) -> bool:
        request_id = message["request_id"]
        request_data = message["data"]
        
        start_time = datetime.now()
        
        try:
            await redis_queue.set_result(request_id, {"status": "processing"})
            
            texts = request_data["texts"]
            task_type = request_data.get("task_type", "general")
            max_length = request_data.get("max_length", 512)
            temperature = request_data.get("temperature", 0.7)
            
            logger.info(f"Worker {self.worker_id} processing real-time request {request_id}, batch_size: {len(texts)}")
            
            cached_results, cache_hit = semantic_cache_manager.check_cache(texts, task_type)
            
            if cache_hit:
                cache_hit_total.inc()
                results = cached_results
                logger.info(f"Cache hit for request {request_id}")
            else:
                cache_miss_total.inc()
                
                results = model_router.route_and_generate(texts, task_type, max_length, temperature)
                
                semantic_cache_manager.store_in_cache(texts, results, task_type)
            
            await redis_queue.set_result(request_id, {
                "status": "completed",
                "results": results,
                "task_type": task_type,
                "cache_hit": cache_hit
            })
            
            duration = (datetime.now() - start_time).total_seconds()
            task_duration_seconds.labels(task_type="real_time").observe(duration)
            task_completed_total.labels(task_type="real_time", status="completed").inc()
            
            logger.info(f"Worker {self.worker_id} completed real-time request {request_id} in {duration:.2f}s")
            return True
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Worker {self.worker_id} failed to process real-time request {request_id}: {error_msg}")
            
            await redis_queue.set_result(request_id, {
                "status": "failed",
                "error": error_msg
            })
            task_completed_total.labels(task_type="real_time", status="failed").inc()
            
            return False

    async def process_request(self, message: dict) -> bool:
        task_type = message.get("task_type", "real_time")
        
        if task_type == "async":
            return await self.process_async_task(message)
        else:
            return await self.process_real_time_request(message)

    async def run(self):
        self.running = True
        logger.info(f"Worker {self.worker_id} started")
        
        asyncio.create_task(self._preload_models())
        
        while self.running:
            await self.pause_event.wait()
            
            if not self.check_system_resources():
                await asyncio.sleep(1)
                continue
            
            try:
                message = await redis_queue.dequeue()
                
                if message:
                    current_queue_size = await redis_queue.get_queue_size()
                    queue_size.set(current_queue_size)
                    
                    await self.process_request(message)
                else:
                    await asyncio.sleep(0.1)
                    
            except asyncio.CancelledError:
                self.running = False
                break
            except Exception as e:
                logger.error(f"Worker {self.worker_id} error: {e}")
                await asyncio.sleep(1)
        
        self.db.close()
        logger.info(f"Worker {self.worker_id} stopped")

    async def _preload_models(self):
        try:
            model_router.preload_models()
            logger.info("LLaMA-Factory API initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LLaMA-Factory API: {e}")

    async def stop(self):
        self.running = False
        self.pause_event.set()

    def pause(self):
        self.pause_event.clear()

    def resume(self):
        self.pause_event.set()