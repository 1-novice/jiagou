import json
import uuid
import asyncio
from redis.asyncio import Redis
from config.settings import settings
from config.logging_config import logger

class RedisQueue:
    def __init__(self):
        self.client = None
        self._connect_lock = asyncio.Lock()

    async def connect(self):
        async with self._connect_lock:
            if self.client is None:
                self.client = Redis(
                    host=settings.REDIS_HOST,
                    port=settings.REDIS_PORT,
                    db=settings.REDIS_DB,
                    decode_responses=True
                )
                try:
                    await self.client.ping()
                    logger.info("Successfully connected to Redis")
                except Exception as e:
                    logger.error(f"Failed to connect to Redis: {e}")
                    raise

    async def enqueue(self, request_data: dict) -> str:
        if not self.client:
            await self.connect()
        
        request_id = str(uuid.uuid4())
        message = {
            "request_id": request_id,
            "data": request_data,
            "timestamp": asyncio.get_event_loop().time()
        }
        
        queue_size = await self.client.llen(settings.REDIS_QUEUE_NAME)
        if queue_size >= settings.MAX_QUEUE_SIZE:
            raise ValueError("Queue is full, please try again later")
        
        await self.client.rpush(settings.REDIS_QUEUE_NAME, json.dumps(message))
        await self.client.setex(
            f"{settings.REDIS_RESULT_PREFIX}{request_id}",
            settings.MESSAGE_EXPIRE_TIME,
            json.dumps({"status": "pending"})
        )
        
        logger.info(f"Enqueued request: {request_id}, queue_size: {queue_size + 1}")
        return request_id

    async def dequeue(self) -> dict:
        if not self.client:
            await self.connect()
        
        message = await self.client.lpop(settings.REDIS_QUEUE_NAME)
        if message:
            return json.loads(message)
        return None

    async def get_queue_size(self) -> int:
        if not self.client:
            await self.connect()
        return await self.client.llen(settings.REDIS_QUEUE_NAME)

    async def set_result(self, request_id: str, result: dict):
        if not self.client:
            await self.connect()
        await self.client.setex(
            f"{settings.REDIS_RESULT_PREFIX}{request_id}",
            settings.MESSAGE_EXPIRE_TIME,
            json.dumps(result)
        )

    async def get_result(self, request_id: str) -> dict:
        if not self.client:
            await self.connect()
        result = await self.client.get(f"{settings.REDIS_RESULT_PREFIX}{request_id}")
        if result:
            return json.loads(result)
        return None

    async def delete_result(self, request_id: str):
        if not self.client:
            await self.connect()
        await self.client.delete(f"{settings.REDIS_RESULT_PREFIX}{request_id}")

redis_queue = RedisQueue()