from prometheus_client import Counter, Gauge, Histogram
from prometheus_client import generate_latest
from fastapi import APIRouter

router = APIRouter(prefix="/metrics")

task_submitted_total = Counter(
    "inference_tasks_submitted_total",
    "Total number of submitted inference tasks",
    ["task_type"]
)

task_completed_total = Counter(
    "inference_tasks_completed_total",
    "Total number of completed inference tasks",
    ["task_type", "status"]
)

task_duration_seconds = Histogram(
    "inference_task_duration_seconds",
    "Duration of inference tasks in seconds",
    ["task_type"]
)

task_progress = Gauge(
    "inference_task_progress",
    "Progress of current inference tasks",
    ["task_id"]
)

queue_size = Gauge(
    "inference_queue_size",
    "Current size of the inference queue"
)

retry_attempts_total = Counter(
    "inference_task_retries_total",
    "Total number of retry attempts",
    ["task_id"]
)

cache_hit_total = Counter(
    "inference_cache_hit_total",
    "Total number of cache hits"
)

cache_miss_total = Counter(
    "inference_cache_miss_total",
    "Total number of cache misses"
)

@router.get("/")
async def get_metrics():
    return generate_latest()