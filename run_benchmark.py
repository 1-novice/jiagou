import asyncio
from benchmark.experiments import experiment_runner
from benchmark.visualization import result_visualizer
from benchmark.metrics_collector import BenchmarkResult
from config.logging_config import logger

async def main():
    logger.info("=== Starting Benchmark Evaluation ===")
    
    try:
        iterations = 1
        logger.info(f"Running {iterations} iteration(s) of all experiments")
        
        all_results = await experiment_runner.run_all_experiments(repeat=iterations)
        
        avg_results = []
        for exp_idx in range(4):
            exp_results = [iteration[exp_idx] for iteration in all_results]
            
            avg_throughput = sum(r.throughput for r in exp_results) / len(exp_results)
            avg_response_time = sum(r.avg_response_time_ms for r in exp_results) / len(exp_results)
            avg_cpu_util = sum(r.cpu_utilization for r in exp_results) / len(exp_results)
            avg_accuracy = sum(r.accuracy for r in exp_results) / len(exp_results)
            avg_loss_rate = sum(r.request_loss_rate for r in exp_results) / len(exp_results)
            avg_timeout_rate = sum(r.timeout_rate for r in exp_results) / len(exp_results)
            avg_cache_hit = sum(r.cache_hit_rate for r in exp_results) / len(exp_results)
            
            avg_results.append(BenchmarkResult(
                experiment_name=exp_results[0].experiment_name,
                throughput=avg_throughput,
                avg_response_time_ms=avg_response_time,
                cpu_utilization=avg_cpu_util,
                accuracy=avg_accuracy,
                request_loss_rate=avg_loss_rate,
                timeout_rate=avg_timeout_rate,
                cache_hit_rate=avg_cache_hit
            ))
        
        print("\n" + "="*80)
        print("性能评测结果汇总")
        print("="*80)
        print(f"{'实验组':<25} {'吞吐量':>15} {'响应时间':>15} {'CPU利用率':>12} {'准确率':>10} {'丢失率':>10} {'超时率':>10} {'缓存命中率':>12}")
        print("-"*80)
        for result in avg_results:
            print(f"{result.experiment_name:<25} {result.throughput:>15.1f} {result.avg_response_time_ms:>15.1f} {result.cpu_utilization:>12.1f}% {result.accuracy:>10.1f}% {result.request_loss_rate:>10.1f}% {result.timeout_rate:>10.1f}% {result.cache_hit_rate:>12.1f}%")
        
        print("\n" + "="*80)
        print("性能提升对比（相对于实验组1）")
        print("="*80)
        baseline = avg_results[0]
        for i, result in enumerate(avg_results[1:], start=2):
            throughput_improvement = ((result.throughput - baseline.throughput) / baseline.throughput * 100)
            latency_reduction = ((baseline.avg_response_time_ms - result.avg_response_time_ms) / baseline.avg_response_time_ms * 100)
            cpu_improvement = ((result.cpu_utilization - baseline.cpu_utilization) / baseline.cpu_utilization * 100)
            
            print(f"\n实验组{i}: {result.experiment_name}")
            print(f"  - 吞吐量提升: {throughput_improvement:>6.1f}%")
            print(f"  - 响应时间降低: {latency_reduction:>6.1f}%")
            print(f"  - CPU利用率提升: {cpu_improvement:>6.1f}%")
        
        result_visualizer.create_comparison_chart(avg_results, output_path="benchmark/comparison_chart.png")
        result_visualizer.create_improvement_chart(avg_results, output_path="benchmark/improvement_chart.png")
        report = result_visualizer.generate_report(avg_results, output_path="benchmark/report.md")
        
        print("\n" + "="*80)
        print("评测报告已生成：benchmark/report.md")
        print("对比图表已生成：benchmark/comparison_chart.png")
        print("提升图表已生成：benchmark/improvement_chart.png")
        print("="*80)
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        print(f"评测失败: {e}")

if __name__ == "__main__":
    asyncio.run(main())