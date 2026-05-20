import asyncio
import sys
from worker.inference_worker import InferenceWorker
from worker.model_loader import model_loader
from message_queue.redis_client import redis_queue
from config.settings import settings
from config.logging_config import logger

workers = []

async def main():
    logger.info("Starting inference worker service")
    
    if not model_loader.load_model():
        logger.error("Failed to load model, exiting")
        sys.exit(1)
    
    await redis_queue.connect()
    
    for i in range(settings.WORKER_COUNT):
        worker = InferenceWorker(worker_id=i)
        workers.append(worker)
        asyncio.create_task(worker.run())
    
    logger.info(f"Started {settings.WORKER_COUNT} worker(s)")
    
    await asyncio.sleep(float('inf'))

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Worker service interrupted")