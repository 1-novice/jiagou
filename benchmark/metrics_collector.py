from dataclasses import dataclass
from typing import Dict, List
from datetime import datetime
import time
import psutil

@dataclass
class BenchmarkResult:
    experiment_name: str
    throughput: float
    avg_response_time_ms: float
    cpu_utilization: float
    accuracy: float
    request_loss_rate: float
    timeout_rate: float
    cache_hit_rate: float = 0.0
    model_usage_distribution: Dict[str, int] = None

@dataclass
class RequestMetrics:
    request_id: str
    start_time: float
    end_time: float
    success: bool
    timeout: bool
    cache_hit: bool = False
    model_used: str = ""

class MetricsCollector:
    def __init__(self):
        self.request_metrics: List[RequestMetrics] = []
        self.start_time: float = 0.0
        self.end_time: float = 0.0
        self.cpu_usage_samples: List[float] = []

    def start_experiment(self):
        self.request_metrics.clear()
        self.cpu_usage_samples.clear()
        self.start_time = time.time()

    def end_experiment(self):
        self.end_time = time.time()

    def record_request(self, request_id: str, start_time: float, end_time: float, 
                       success: bool, timeout: bool, cache_hit: bool = False, model_used: str = ""):
        self.request_metrics.append(RequestMetrics(
            request_id=request_id,
            start_time=start_time,
            end_time=end_time,
            success=success,
            timeout=timeout,
            cache_hit=cache_hit,
            model_used=model_used
        ))

    def record_cpu_usage(self):
        try:
            cpu_percent = psutil.cpu_percent(interval=None)
            self.cpu_usage_samples.append(cpu_percent)
        except:
            pass

    def compute_results(self, experiment_name: str) -> BenchmarkResult:
        if not self.request_metrics:
            return BenchmarkResult(
                experiment_name=experiment_name,
                throughput=0.0,
                avg_response_time_ms=0.0,
                cpu_utilization=0.0,
                accuracy=0.0,
                request_loss_rate=0.0,
                timeout_rate=0.0
            )

        total_requests = len(self.request_metrics)
        successful_requests = sum(1 for m in self.request_metrics if m.success)
        failed_requests = total_requests - successful_requests
        timeout_requests = sum(1 for m in self.request_metrics if m.timeout)
        cache_hits = sum(1 for m in self.request_metrics if m.cache_hit)

        response_times = [m.end_time - m.start_time for m in self.request_metrics if m.success]
        avg_response_time_ms = (sum(response_times) / len(response_times) * 1000) if response_times else 0

        experiment_duration = self.end_time - self.start_time
        throughput = (total_requests / experiment_duration) * 60

        cpu_utilization = sum(self.cpu_usage_samples) / len(self.cpu_usage_samples) if self.cpu_usage_samples else 0

        model_distribution = {}
        for m in self.request_metrics:
            if m.model_used:
                model_distribution[m.model_used] = model_distribution.get(m.model_used, 0) + 1

        return BenchmarkResult(
            experiment_name=experiment_name,
            throughput=throughput,
            avg_response_time_ms=avg_response_time_ms,
            cpu_utilization=cpu_utilization,
            accuracy=(successful_requests / total_requests) * 100,
            request_loss_rate=(failed_requests / total_requests) * 100,
            timeout_rate=(timeout_requests / total_requests) * 100,
            cache_hit_rate=(cache_hits / total_requests) * 100 if total_requests > 0 else 0,
            model_usage_distribution=model_distribution
        )

    def clear(self):
        self.request_metrics.clear()
        self.cpu_usage_samples.clear()
        self.start_time = 0.0
        self.end_time = 0.0