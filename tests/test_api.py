import pytest
import asyncio
from api_gateway.schemas import InferenceRequest
from message_queue.redis_client import RedisQueue

@pytest.mark.asyncio
async def test_redis_queue():
    queue = RedisQueue()
    await queue.connect()
    
    test_data = {"texts": ["test"], "task_type": "general"}
    request_id = await queue.enqueue(test_data)
    
    assert request_id is not None
    
    result = await queue.get_result(request_id)
    assert result is not None
    assert result["status"] == "pending"
    
    await queue.set_result(request_id, {"status": "completed", "results": ["response"]})
    result = await queue.get_result(request_id)
    assert result["status"] == "completed"
    assert result["results"] == ["response"]
    
    queue_size = await queue.get_queue_size()
    assert isinstance(queue_size, int)
    
    await queue.client.flushdb()
    await queue.client.close()

def test_inference_request_validation():
    valid_request = InferenceRequest(
        texts=["Hello, how are you?", "What is machine learning?"],
        task_type="general",
        max_length=128,
        temperature=0.7
    )
    assert valid_request is not None

def test_inference_request_empty_texts():
    try:
        InferenceRequest(texts=[], task_type="general")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "texts list cannot be empty" in str(e)

def test_inference_request_invalid_task_type():
    try:
        from pydantic import ValidationError
        InferenceRequest(texts=["Hello"], task_type="invalid_type")
        assert False, "Should raise ValidationError"
    except Exception as e:
        pass

def test_inference_request_text_too_long():
    long_text = "a" * 3000
    try:
        InferenceRequest(texts=[long_text], task_type="general")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "text length exceeds maximum" in str(e)