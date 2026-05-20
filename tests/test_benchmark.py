import pytest
import asyncio
from benchmark.test_dataset import TestDataset, test_dataset
from benchmark.metrics_collector import MetricsCollector, BenchmarkResult
from benchmark.visualization import ResultVisualizer

def test_test_dataset():
    dataset = TestDataset()
    
    assert len(dataset) == 50
    
    simple_samples = dataset.get_simple_samples()
    assert len(simple_samples) == 30
    
    complex_samples = dataset.get_complex_samples()
    assert len(complex_samples) == 20
    
    for sample in dataset.get_samples():
        assert sample.id is not None
        assert sample.texts is not None
        assert sample.task_type is not None
        assert sample.complexity in ["simple", "complex"]

def test_metrics_collector():
    import time
    collector = MetricsCollector()
    
    collector.start_experiment()
    time.sleep(0.01)
    
    collector.record_request(
        request_id="test_1",
        start_time=0.0,
        end_time=0.5,
        success=True,
        timeout=False,
        cache_hit=True,
        model_used="small_model"
    )
    
    collector.record_request(
        request_id="test_2",
        start_time=0.5,
        end_time=1.2,
        success=True,
        timeout=False,
        cache_hit=False,
        model_used="large_model"
    )
    
    collector.record_request(
        request_id="test_3",
        start_time=1.2,
        end_time=2.0,
        success=False,
        timeout=True
    )
    
    collector.end_experiment()
    
    result = collector.compute_results("Test Experiment")
    
    assert result.experiment_name == "Test Experiment"
    assert result.throughput > 0
    assert result.avg_response_time_ms > 0
    assert result.accuracy == (2 / 3) * 100
    assert result.request_loss_rate == (1 / 3) * 100
    assert result.timeout_rate == (1 / 3) * 100
    assert result.cache_hit_rate == (1 / 3) * 100
    
    assert result.model_usage_distribution is not None
    assert "small_model" in result.model_usage_distribution
    assert "large_model" in result.model_usage_distribution

def test_metrics_collector_empty():
    collector = MetricsCollector()
    
    collector.start_experiment()
    collector.end_experiment()
    
    result = collector.compute_results("Empty Experiment")
    
    assert result.throughput == 0.0
    assert result.avg_response_time_ms == 0.0
    assert result.gpu_utilization == 0.0
    assert result.accuracy == 0.0
    assert result.request_loss_rate == 0.0
    assert result.timeout_rate == 0.0

def test_metrics_collector_clear():
    collector = MetricsCollector()
    
    collector.start_experiment()
    collector.record_request(
        request_id="test",
        start_time=0.0,
        end_time=0.5,
        success=True,
        timeout=False
    )
    collector.end_experiment()
    
    collector.clear()
    
    result = collector.compute_results("Cleared Experiment")
    assert result.throughput == 0.0

def test_visualizer_report_generation():
    visualizer = ResultVisualizer()
    
    results = [
        BenchmarkResult(
            experiment_name="实验组1",
            throughput=100,
            avg_response_time_ms=2000,
            gpu_utilization=30,
            accuracy=95,
            request_loss_rate=2,
            timeout_rate=1,
            cache_hit_rate=0
        ),
        BenchmarkResult(
            experiment_name="实验组2",
            throughput=150,
            avg_response_time_ms=1500,
            gpu_utilization=45,
            accuracy=95,
            request_loss_rate=1,
            timeout_rate=0.5,
            cache_hit_rate=0
        ),
        BenchmarkResult(
            experiment_name="实验组3",
            throughput=200,
            avg_response_time_ms=1000,
            gpu_utilization=60,
            accuracy=95,
            request_loss_rate=0.5,
            timeout_rate=0.2,
            cache_hit_rate=20
        ),
        BenchmarkResult(
            experiment_name="实验组4",
            throughput=280,
            avg_response_time_ms=700,
            gpu_utilization=75,
            accuracy=96,
            request_loss_rate=0.1,
            timeout_rate=0.1,
            cache_hit_rate=45
        )
    ]
    
    report = visualizer.generate_report(results)
    
    assert "# 性能评测报告" in report
    assert "## 实验概述" in report
    assert "## 性能对比表格" in report
    assert "实验组1" in report
    assert "实验组4" in report
    
    print("\nGenerated Report Preview:")
    print("="*60)
    print(report[:1500])
    print("="*60)

def test_sample_by_task_type():
    general_samples = test_dataset.get_samples_by_task_type("general")
    assert len(general_samples) > 0
    
    code_samples = test_dataset.get_samples_by_task_type("code_explanation")
    assert len(code_samples) > 0
    
    classification_samples = test_dataset.get_samples_by_task_type("text_classification")
    assert len(classification_samples) > 0