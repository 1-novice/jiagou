import aiohttp
import asyncio
from datetime import datetime
from config.logging_config import logger

class WebhookNotifier:
    def __init__(self):
        self.session = None

    async def get_session(self):
        if self.session is None:
            self.session = aiohttp.ClientSession()
        return self.session

    async def send_notification(self, webhook_url: str, task_id: str, status: str, result_url: str = None, error_message: str = None):
        if not webhook_url:
            return False

        payload = {
            "task_id": task_id,
            "status": status,
            "timestamp": datetime.utcnow().isoformat(),
            "result_url": result_url,
            "error_message": error_message
        }

        max_retries = 3
        backoff_seconds = [5, 10, 15]

        for attempt in range(max_retries):
            try:
                session = await self.get_session()
                async with session.post(
                    webhook_url,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as response:
                    if response.status == 200:
                        logger.info(f"Webhook notification sent successfully for task {task_id}")
                        return True
                    else:
                        logger.warning(f"Webhook notification failed (status {response.status}) for task {task_id}")
            except Exception as e:
                logger.error(f"Webhook notification error for task {task_id}: {e}")
            
            if attempt < max_retries - 1:
                await asyncio.sleep(backoff_seconds[attempt])

        logger.error(f"Failed to send webhook notification after {max_retries} attempts for task {task_id}")
        return False

    async def close(self):
        if self.session:
            await self.session.close()

webhook_notifier = WebhookNotifier()